"""Train and calibrate the reaching JEPA (src/jepa_reach.py) on the first reaches of successful demos (src/reach_data.py).

  python src/train_jepa_reach.py train      -> log/jepa_reach/jepa.pt    (fit demos; the best step on the stop demos)
  python src/train_jepa_reach.py calibrate  adds the error quantiles per horizon and hand from the calib demos, with the plans
                                            ACT really makes there; required by the controller

The joints given to the predictor are the measured ones of steps s+1 .. t in training. ACT is trained to output exactly
these, so a chunk of ACT takes their place later. A little noise is added, as a chunk is never followed exactly."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from jepa_reach import ROI, SCALE, Encoder, Jepa, Predictor
from reach_data import CKPT, DATASET, SETS, demos, reach
from rereach import SIDES

OUT = Path('log/jepa_reach/jepa.pt')
NEAR = 64       # patches around the gripper in the error: 64 x 64 px of the 320 x 240 image


def load_images(data):
    """d['images']: dict step -> image row; only the steps of the first reaches are read"""
    maps = {split: np.load(DATASET / split / 'camera_right.npy', mmap_mode='r') for split in ('train', 'eval', 'test')}
    for d in data:
        spans = [reach(d['first'], side) for side in SIDES]
        d['offset'] = min(a for a, _ in spans)
        d['images'] = np.array(maps[d['split']][d['index'], d['offset']:max(b for _, b in spans) + 1])
    return data


def sample(data, features, base, rng, batch, horizon, device, noise):
    """Random (s, t) of one hand's first reach; the horizon is uniform over what the reach allows"""
    rows = []
    for i in rng.integers(len(data), size=batch):
        d = data[i]
        a, b = reach(d['first'], ('left', 'right')[rng.integers(2)])
        h = int(rng.integers(1, min(horizon, b - a) + 1))
        s = int(rng.integers(a, b - h + 1))
        rows.append((i, s, h))
    longest = max(h for *_, h in rows)
    actions = np.zeros((batch, longest, 18), np.float32)
    for k, (i, s, h) in enumerate(rows):
        actions[k, :h] = data[i]['q'][s + 1:s + h + 1]
    start = np.stack([data[i]['q'][s] for i, s, _ in rows])
    at = lambda shift: features[torch.tensor([base[i] + s + h * shift - data[i]['offset'] for i, s, h in rows], device=device)].float()
    actions = torch.tensor(actions, device=device)
    return (at(0), torch.tensor(start, device=device), actions + noise * torch.randn_like(actions),
            torch.tensor([h for *_, h in rows], device=device)), at(1)


def train(args):
    torch.manual_seed(args.seed)
    rng, device = np.random.default_rng(args.seed), args.device
    data = load_images([d for d in demos()[0] if d['set'] in ('fit', 'stop')])
    encoder = Encoder(pretrained=True).to(device)
    maps = [torch.cat([encoder(torch.tensor(x, device=device)) for x in np.array_split(d['images'], max(1, len(d['images']) // 64))]) for d in data]
    fit = [i for i, d in enumerate(data) if d['set'] == 'fit']
    pool = torch.cat([maps[i] for i in fit]).flatten(0, 1)
    f_mean, f_std = pool.mean(0), pool.std(0) + 1e-4
    q = np.concatenate([d['states'][:, :18] for d in data if d['set'] == 'fit'])
    q_mean, q_std = q.mean(0), q.std(0) + 1e-4
    sets = {}
    for name in ('fit', 'stop'):
        part = [i for i, d in enumerate(data) if d['set'] == name]
        for i in part:
            data[i]['q'] = ((data[i]['states'][:, :18] - q_mean) / q_std).astype(np.float32)
        x = torch.cat([((maps[i] - f_mean) / f_std).half() for i in part])
        sets[name] = [data[i] for i in part], x, np.cumsum([0] + [len(maps[i]) for i in part[:-1]])
    del maps, pool
    net = Predictor(sets['fit'][1].shape[1], horizon=args.horizon).to(device)
    print({k: (len(v[0]), tuple(v[1].shape)) for k, v in sets.items()}, 'parameters', sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.1)
    check_rng = np.random.default_rng(1)
    checks = [sample(*sets['stop'], check_rng, args.batch, args.horizon, device, 0) for _ in range(12)]
    best, started = (np.inf, None, 0), time.time()
    for step in range(1, args.steps + 1):
        inputs, target = sample(*sets['fit'], rng, args.batch, args.horizon, device, args.noise)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = torch.nn.functional.smooth_l1_loss(net(*inputs).float(), target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step % args.every == 0:
            net.eval()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                e = np.mean([((net(*i).float() - t) ** 2).mean().item() for i, t in checks])
                same = np.mean([((i[0] - t) ** 2).mean().item() for i, t in checks])
                other = np.mean([((net(i[0], i[1], i[2].roll(1, 0), i[3]).float() - t) ** 2).mean().item() for i, t in checks])
            net.train()
            print(f'{step} train {loss.item():.4f} | unseen day: error {e:.4f}, feature of s kept {same:.4f}, joints of another demo {other:.4f} | {time.time() - started:.0f} s', flush=True)
            if e < best[0]:
                best = e, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, step
    fitted = np.load(DATASET / 'scene_shift_fit.npz')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(predictor=best[1], config=net.config, encoder=encoder.state_dict(),
                    norm=dict(f_mean=f_mean.cpu(), f_std=f_std.cpu(), q_mean=torch.tensor(q_mean).float(), q_std=torch.tensor(q_std).float()),
                    gripper={k: fitted[k] for k in ('J_left', 'b_left', 'J_right', 'b_right')},
                    meta=dict(roi=ROI, scale=SCALE, near=args.near, step=best[2], error=best[0], args={k: str(v) for k, v in vars(args).items()},
                              fit=[d['name'] for d in sets['fit'][0]], stop=[d['name'] for d in sets['stop'][0]])), args.out)
    print(f'-> {args.out} (step {best[2]}, error {best[0]:.4f})')


def act_plans(data, ckpt, device):
    """d['plans']: (T', 50, 18) planned joints and widths of ACT at every step of d['images']"""
    from regrasp_reach_eval import Planner
    planner = Planner(ckpt, device)
    for d in data:
        n = len(d['images'])
        states = d['states'][d['offset']:d['offset'] + n].astype(np.float32)
        d['plans'] = np.concatenate([planner(list(states[k:k + 64]), list(d['images'][k:k + 64]))[..., :18] for k in range(0, n, 64)])
    return data


def pair_errors(jepa, d, side, pairs, features, starts=None, target=None):
    """Raw error of the chunk made at s, seen at t, for [(s, t)]; features / target are maps per step from d['offset']"""
    o, out = d['offset'], []
    target = features if target is None else target
    for k in range(0, len(pairs), 128):
        part = pairs[k:k + 128]
        s, t = (np.array(v) - o for v in zip(*part))
        q = d['states'][o:o + len(d['images']), :18]
        predicted = jepa.predict(features[s], (q if starts is None else starts)[s], [d['plans'][a, :b - a] for a, b in zip(s, t)])
        out.append(jepa.error(predicted, target[t], q[t], side).cpu().numpy())
    return np.concatenate(out)


def calibrate(args):
    jepa = Jepa(args.out, args.device)
    jepa.meta['near'] = args.near
    data = act_plans(load_images([d for d in demos()[0] if d['set'] == 'calib']), args.ckpt, args.device)
    horizon, table = jepa.predictor.horizon, {}
    rows = {side: [[] for _ in range(horizon)] for side in SIDES}
    for d in data:
        features = jepa.encode(d['images'])
        for side in SIDES:
            a, b = reach(d['first'], side)
            pairs = [(s, t) for t in range(a + 1, b + 1) for s in range(max(a, t - horizon), t)]
            for (s, t), e in zip(pairs, pair_errors(jepa, d, side, pairs, features)):
                rows[side][t - s - 1].append(e)
    for side in SIDES:
        pooled = [np.concatenate(rows[side][max(0, h - 2):h + 3]) for h in range(horizon)]      # neighbours within 2 steps
        table[side] = {name: np.array([np.quantile(v, p) for v in pooled]) for name, p in (('q50', .5), ('q90', .9), ('q99', .99))}
        print(side, len(data), 'demos; q50/q90/q99 at horizon 1, 10, 25, 49:', [tuple(round(float(table[side][k][h - 1]), 3) for k in table[side]) for h in (1, 10, 25, horizon)])
    saved = torch.load(args.out, map_location='cpu', weights_only=False)
    saved['calibration'], saved['meta']['near'] = table, args.near
    saved['meta']['calib'], saved['meta']['calib_ckpt'] = [d['name'] for d in data], str(args.ckpt)
    torch.save(saved, args.out)
    print('calibration added to', args.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['train', 'calibrate'])
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--ckpt', type=Path, default=CKPT)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--noise', type=float, default=.02, help='SD added to the planned joints, in training SDs')
    p.add_argument('--horizon', type=int, default=49)
    p.add_argument('--near', type=int, default=NEAR, help='patches around the gripper in the error')
    p.add_argument('--every', type=int, default=250)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    train(a) if a.command == 'train' else calibrate(a)
