"""Pretrain the residual tactile encoder of each gripper (docs/residual_tactile_encoder_design.md). ACT is not touched.

Data: v4 demos (train split fits, eval split stops the predictor, test split is only reported) and, unless --no-real,
real runs up to --real-until that did not use the binary gripper. The 12-15/12-16 binary-gripper runs are the test set
of the evaluation plan and are never loaded. Demos are smoothed again with past frames only, as on the robot.

1) force predictor: cross-fitted by episode; the residual of a training episode comes from the fold that did not see it.
2) event encoder: predictor frozen, trained to reconstruct the current tactile frame.

  python src/pretrain_residual_tactile.py --out log/residual_tactile/resid            # proposed: residual, continuous 8-d
  python src/pretrain_residual_tactile.py --out log/residual_tactile/raw --no-subtract
  python src/pretrain_residual_tactile.py --out log/residual_tactile/vq16 --codes 16
  python src/pretrain_residual_tactile.py --out log/residual_tactile/gruonly --direct        # GRU only, no CMP
  python src/pretrain_residual_tactile.py --out /tmp/x --smoke                        # 8 episodes, 2 epochs

Writes left.pt, right.pt (residual_tactile.load_side) and metrics.json.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from residual_tactile import SIDES, ResidualTactileConfig, SideEncoder, gaussian_nll, history, load_demos, save_side

ROOT = Path(__file__).resolve().parents[1]
PREPRO = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
OBSERVED = [f'observed_{i}' for i in range(216)]
CLOSED = .010           # m, gripper width


def load_real(until, limit=None):
    """Real runs started on or before `until` (YYYY-MM-DD). Binary-gripper runs are refused whatever their date."""
    episodes = []
    for path in sorted((ROOT / 'output/online').glob('*/run.json')):
        run, table = json.loads(path.read_text()), path.with_name('inference.csv')
        if run.get('binary_gripper') or str(run.get('started', '9999'))[:10] > until or not table.is_file():
            continue
        if not set(OBSERVED) <= set(pd.read_csv(table, nrows=0).columns):
            continue
        states = pd.read_csv(table, usecols=OBSERVED)[OBSERVED].to_numpy(float)
        if len(states) < 60 or not np.isfinite(states).all():
            continue
        episodes.append((f'real/{path.parent.name}', states))
        if limit and len(episodes) == limit:
            break
    return episodes


def choose(states, side, rng, open_share=.25):
    """All closed frames and a share of the open ones."""
    return np.flatnonzero((states[:, SIDES[side]['width']] < CLOSED) | (rng.random(len(states)) < open_share))


def mse(mu, log_var, target):
    return ((target - mu) ** 2).mean()


def fit_predictor(net, train, stop, epochs, seed, loss_function=gaussian_nll):
    torch.manual_seed(seed)
    (x, y), (xv, yv) = train, stop
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, bad, state = float('inf'), 0, None
    for _ in range(epochs):
        net.train()
        for batch in torch.randperm(len(x), device=x.device).split(512):
            optimizer.zero_grad()
            loss_function(*net(x[batch]), y[batch]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            loss = loss_function(*net(xv), yv).item()
        if not np.isfinite(loss):
            raise RuntimeError('force predictor diverged')
        if loss < best:
            best, bad, state = loss, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad == 5:
                break
    net.load_state_dict(state)
    net.eval()
    return best


def fit_event(event, residual, mu, contact, epochs, seed, beta=.25):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(event.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(epochs):
        event.train()
        total = 0.
        for batch in torch.randperm(len(mu), device=mu.device).split(512):
            h, _, commit = event(residual[batch])
            loss = ((event.reconstruct(h, mu[batch]) - contact[batch]) ** 2).mean() + beta * commit
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
    event.eval()
    return total / len(mu)


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def train_side(side, config, data, device, epochs, event_epochs, seed):
    """data: {'train': [(name, states)], 'eval': ..., 'test': ...}; 'train' may include real runs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SideEncoder(side, config).to(device)
    tensors = {k: [(name, torch.tensor(s, device=device), torch.tensor(choose(s, side, rng), device=device)) for name, s in v]
               for k, v in data.items()}
    force = torch.cat([s[:, list(SIDES[side]['force'])].float() for _, s, _ in tensors['train']])
    model.force_mean.copy_(force.mean(0))
    model.force_std.copy_(force.std(0) + 1e-6)
    closed = [model.contact(s)[s[:, SIDES[side]['width']] < CLOSED] for _, s, _ in tensors['train']]
    model.contact_std.copy_(torch.cat(closed).std())

    def pairs(episodes):
        return (torch.cat([history(model.force(s), config.force_steps)[use] for _, s, use in episodes]),
                torch.cat([model.contact(s)[use] for _, s, use in episodes]))

    order = rng.permutation(len(tensors['train']))
    folds = {tensors['train'][i][0]: int(k % config.folds) for k, i in enumerate(order)}
    metrics = dict(train_episodes=len(folds), train_frames=int(sum(len(u) for _, _, u in tensors['train'])))
    if config.subtract:
        stop = pairs(tensors['eval'])
        metrics['predictor_stop_mse' if config.direct else 'predictor_stop_nll'] = [
            fit_predictor(net, pairs([e for e in tensors['train'] if folds[e[0]] != k]), stop, epochs, seed + k,
                          mse if config.direct else gaussian_nll)
            for k, net in enumerate(model.predictors)]
    model.eval()
    if not config.direct:
        with torch.no_grad():
            outputs = [(model(s, fold=folds[name] if config.subtract else None), use) for name, s, use in tensors['train']]
            windows = torch.cat([history(o['residual'], config.window)[use] for o, use in outputs])
            mu, contact = (torch.cat([o[k][use] for o, use in outputs]) for k in ('mu', 'contact'))
        metrics['event_train_loss'] = fit_event(model.event, windows, mu, contact, event_epochs, seed)
    model.eval()
    with torch.no_grad():       # demos of the test split, closed frames
        out = [(model(s), s[:, SIDES[side]['width']] < CLOSED) for _, s, _ in tensors['test']]
        get = lambda k: torch.cat([o[k][m] for o, m in out])
        contact, mu, log_var, h = (get(k) for k in ('contact', 'mu', 'log_var', 'h'))
        metrics['test'] = dict(frames=len(h), feature_sd=h.std(0).tolist())
        if not config.direct:
            metrics['test']['reconstruction_r2'] = r2(contact, model.event.reconstruct(h, mu))
        if config.direct:
            metrics['test']['prediction_r2'] = r2(contact, mu)
        elif config.subtract:
            metrics['test'].update(nll=float(gaussian_nll(mu, log_var, contact)), prediction_r2=r2(contact, mu),
                                   mean_z2=float(((contact - mu) ** 2 * torch.exp(-log_var)).mean()))
        if config.codes:
            metrics['test']['code_share'] = (torch.bincount(get('code'), minlength=config.codes) / len(h)).tolist()
    return model, folds, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sides', nargs='+', choices=SIDES, default=list(SIDES))
    parser.add_argument('--no-subtract', action='store_true', help='Encode the tactile itself instead of the residual')
    parser.add_argument('--direct', action='store_true',
                        help='No CMP: GRU trained with the squared error, its 90-d residual goes to ACT as it is')
    parser.add_argument('--codes', type=int, default=0, help='Codebook size of the VQ variant (0 = continuous)')
    parser.add_argument('--feature-dim', type=int, default=8)
    parser.add_argument('--scalar-sigma', action='store_true', help='One sigma for all channels, as in the paper')
    parser.add_argument('--no-real', action='store_true', help='Fit on the demos only')
    parser.add_argument('--real-until', default='2026-12-14')
    parser.add_argument('--epochs', type=int, default=40, help='Maximum for the predictor (early stopping)')
    parser.add_argument('--event-epochs', type=int, default=25)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='8 episodes per source and 2 epochs')
    args = parser.parse_args(argv)
    if args.codes < 0 or args.codes == 1:
        parser.error('--codes must be 0 or at least 2')
    if args.direct and (args.no_subtract or args.codes or args.scalar_sigma):
        parser.error('--direct has no event encoder and no sigma; drop --no-subtract/--codes/--scalar-sigma')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f'{args.out} is not empty')
    torch.set_num_threads(args.threads)
    limit, epochs, event_epochs = (8, 2, 2) if args.smoke else (None, args.epochs, args.event_epochs)
    data = {split: load_demos(PREPRO, split, limit) for split in ('train', 'eval', 'test')}
    real = [] if args.no_real else load_real(args.real_until, limit)
    print({k: len(v) for k, v in data.items()}, 'real', len(real), flush=True)
    data['train'] = data['train'] + real
    config = ResidualTactileConfig(subtract=not args.no_subtract, codes=args.codes, feature_dim=args.feature_dim,
                                   diagonal_sigma=not args.scalar_sigma, direct=args.direct)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for side in args.sides:
        model, folds, metrics[side] = train_side(side, config, data, args.device, epochs, event_epochs, args.seed)
        save_side(args.out / f'{side}.pt', model, folds=folds, metrics=metrics[side], smoke=args.smoke, seed=args.seed)
        print(side, json.dumps(metrics[side]), flush=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / 'metrics.json').write_text(json.dumps(dict(args=settings, metrics=metrics), indent=1))


if __name__ == '__main__':
    main()
