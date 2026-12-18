"""Does the policy read the sock position from the image when it plans the reach?

Failure it targets (docs/rgb_aug_progress.md §7.7): on the real robot, the state-dropout model closed the
left gripper at the 5 cm arm pose whatever the sock position. start_metrics and gating_eval feed the
demonstrated states, which already carry the reach, so they cannot see this.

Test: at the start of an episode every demonstration has the same arm pose (spread 0 at t = 0, about 3 deg
of motion by t = 10), so the only position cue is the sock in the image. For frames t in --frames:
  input     image(t) of the episode, state = --state (fixed: mean train state at t; own: the episode's)
  planned   left-arm joints (0-6, deg) of the whole predicted chunk, steps k = 0..K-1
  score     projection of the plan on the demonstrated position direction, per step:
              score = sum_k (plan_k - m5_k) . d_k / sum_k |d_k|^2,  d_k = m15_k - m5_k
            m5 / m15 = mean train trajectory of the 5 / 15 cm demos at time t + k.
            0 = the 5 cm plan, 1 = the 15 cm plan.
The same score of the demonstrated trajectory itself (frames t .. t+K-1) is the reference.

summary.csv, per checkpoint x source:
  gain        slope of score over sock position, divided by the slope of the demo reference
              (1 = moves the reach with the sock like the demos, 0 = ignores the sock)
  gain_lo/hi  95% interval, episode-level bootstrap
  spearman    rank correlation of score and position
  score_<p>   mean score at each position
Sources: demo splits (--splits) and real runs (--online, inputs/*.png + inference.csv; position from the
run name, checkpoint from run.json, only runs of the checkpoint itself unless --online_any).

  python src/position_readout_eval.py --ckpt A.ckpt B.ckpt --splits test train \\
      --online 'output/online/eval_*normal*cm*' --out output/position_readout/run
"""
import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attention_eval import load_policy  # noqa: E402
from residual_tactile import checkpoint_features  # noqa: E402
from tactile_empty_pattern import checkpoint_pattern  # noqa: E402

LEFT_ARM = list(range(7))
POSITIONS = (5.0, 7.5, 10.0, 12.5, 15.0)


def position(name):
    m = re.search(r'_([0-9.]+)cm', name)
    return float(m.group(1)) if m else None


def demo_split(dataset_dir, split):
    root = dataset_dir / split
    states = np.load(root / 'robot_states.npy', mmap_mode='r')
    images = np.load(root / 'camera_right.npy', mmap_mode='r')
    names = [r['episode'] for r in csv.DictReader((root / 'episodes.csv').open())]
    lengths = np.diff(np.load(root / 'episode_end.npy'), prepend=0)
    for i, name in enumerate(names):
        yield dict(source=f'demo_{split}', name=name, pos=position(name), length=int(lengths[i]),
                   state=lambda t, i=i: np.asarray(states[i, t], dtype=np.float32),
                   image=lambda t, i=i: np.asarray(images[i, t]))


def online_runs(pattern):
    for d in sorted(Path(p) for p in glob.glob(pattern)):
        if not (d / 'run.json').exists() or position(d.name) is None:
            continue
        info = json.loads((d / 'run.json').read_text())
        if info.get('aac_mode') not in (None, 'off'):
            continue
        cols = [f'observed_{i}' for i in range(216)]
        with (d / 'inference.csv').open() as stream:
            reader = csv.DictReader(stream)
            rows = [[float(r[c]) for c in cols] for _, r in zip(range(60), reader)]
        if len(rows) < 30:
            continue
        S = np.asarray(rows, dtype=np.float32)
        yield dict(source='online', S=S, name=d.name, pos=position(d.name), length=len(S), ckpt=info['ckpt_path'],
                   state=lambda t, S=S: S[t],
                   image=lambda t, d=d: np.asarray(Image.open(d / 'inputs' / f'{t:06d}.png').convert('RGB')))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', type=Path, nargs='+', required=True)
    parser.add_argument('--dataset_dir', type=Path, default=Path('dataset/prepro_data/sock_regrasping_dataset_v4_rgb'))
    parser.add_argument('--splits', nargs='*', default=['test'])
    parser.add_argument('--online', help='Glob of real runs (output/online/<run>)')
    parser.add_argument('--online_any', action='store_true', help='Use every real run with every checkpoint')
    parser.add_argument('--frames', type=int, nargs='+', default=[0, 2, 4, 6, 8, 10])
    parser.add_argument('--state', choices=('fixed', 'own'), default='fixed')
    parser.add_argument('--boot', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', type=Path, default=Path('output/position_readout'))
    args = parser.parse_args()

    # Reference trajectories from the train demonstrations.
    train = list(demo_split(args.dataset_dir, 'train'))
    S = np.load(args.dataset_dir / 'train' / 'robot_states.npy', mmap_mode='r')
    horizon = max(args.frames) + 100
    if min(e['length'] for e in train) < horizon:
        raise SystemExit(f'Train episodes shorter than {horizon} frames')
    mean_traj = {p: np.rad2deg(np.mean([S[i, :horizon][:, LEFT_ARM] for i, e in enumerate(train) if e['pos'] == p], 0))
                 for p in POSITIONS}
    fixed_state = {t: np.asarray(S[:, t].mean(0), dtype=np.float32) for t in args.frames}

    def score(traj, t):
        """traj (K, 7) deg for times t .. t+K-1."""
        k = len(traj)
        m5, d = mean_traj[5.0][t:t + k], mean_traj[15.0][t:t + k] - mean_traj[5.0][t:t + k]
        return float(((traj - m5) * d).sum() / (d * d).sum())

    episodes = [e for s in args.splits for e in demo_split(args.dataset_dir, s)]
    online = list(online_runs(args.online)) if args.online else []
    rows = []
    for ckpt in args.ckpt:
        model, config, _ = load_policy(ckpt, args.device, state_transform=True)
        empty_pattern = checkpoint_pattern(ckpt.parent, config)
        K = int(config['num_queries'])
        tag = f'{ckpt.parent.parent.name}/{ckpt.parent.name}/{ckpt.stem}'
        with np.load(ckpt.with_name('dataset_stats.npz')) as s:
            st = {k: s[k].astype(np.float32) for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')}
        residual, own, fixed = checkpoint_features(ckpt, config), {}, None
        if residual:
            own = {s: residual.split(args.dataset_dir, s) for s in {'train', *args.splits}}
            fixed = {t: np.mean([h[t] for h in own['train'].values()], 0) for t in args.frames}
        mine = [e for e in online if args.online_any or Path(e['ckpt']).resolve() == ckpt.resolve()
                or e['ckpt'] == str(ckpt)]
        for e in episodes + mine:
            ts = [t for t in args.frames if t < e['length']]
            q = np.stack([fixed_state[t] if args.state == 'fixed' else e['state'](t) for t in ts])
            if empty_pattern is not None:
                q = empty_pattern.apply(q)
            q = (q - st['qpos_mean']) / st['qpos_std']
            if residual:
                if args.state == 'fixed':
                    h = fixed
                else:
                    h = residual.episode(e['S']) if e['source'] == 'online' else own[e['source'][5:]][e['name']]
                q = np.concatenate([q, np.stack([h[t] for t in ts])], 1)
            q = torch.as_tensor(q, device=args.device)
            x = torch.stack([torch.from_numpy(np.ascontiguousarray(e['image'](t))).permute(2, 0, 1).float().div(255)
                             for t in ts]).to(args.device)[:, None]
            with torch.inference_mode():
                a = model(q, x).cpu().numpy() * st['action_std'] + st['action_mean']
            plan = np.mean([score(np.rad2deg(a[j][:, LEFT_ARM]), t) for j, t in enumerate(ts)])
            row = dict(checkpoint=tag, source=e['source'], episode=e['name'], pos=e['pos'], score=round(plan, 4))
            if e['source'].startswith('demo') and e['length'] >= max(ts) + K:
                traj = [np.rad2deg(np.stack([e['state'](u)[LEFT_ARM] for u in range(t, t + K)])) for t in ts]
                row['demo_score'] = round(float(np.mean([score(tr, t) for tr, t in zip(traj, ts)])), 4)
            rows.append(row)
        print(f'{tag}: {len(episodes)} demo episodes, {len(mine)} real runs', flush=True)
        del model
        torch.cuda.empty_cache()

    # Summary: slope of score over position relative to the demo reference slope.
    rng = np.random.default_rng(args.seed)
    slope = lambda p, y: float(np.polyfit(p, y, 1)[0]) if len(set(p)) > 1 else np.nan  # noqa: E731
    demo_rows = [r for r in rows if 'demo_score' in r and r['checkpoint'] == rows[0]['checkpoint']]
    ref = slope([r['pos'] for r in demo_rows], [r['demo_score'] for r in demo_rows])
    summary = []
    for tag in dict.fromkeys(r['checkpoint'] for r in rows):
        for source in dict.fromkeys(r['source'] for r in rows):
            part = [r for r in rows if r['checkpoint'] == tag and r['source'] == source]
            if len(part) < 3:
                continue
            p = np.array([r['pos'] for r in part]); y = np.array([r['score'] for r in part])
            boots = []
            for _ in range(args.boot):
                i = rng.choice(len(p), len(p))
                if len(set(p[i])) > 1:
                    boots.append(slope(p[i], y[i]) / ref)
            rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
            entry = dict(checkpoint=tag, source=source, episodes=len(part),
                         gain=round(slope(p, y) / ref, 3),
                         gain_lo=round(float(np.percentile(boots, 2.5)), 3),
                         gain_hi=round(float(np.percentile(boots, 97.5)), 3),
                         spearman=round(float(np.corrcoef(rank(p), rank(y))[0, 1]), 3))
            for q in POSITIONS:
                sel = y[p == q]
                entry[f'score_{q:g}'] = round(float(sel.mean()), 3) if len(sel) else ''
            summary.append(entry)
    demo_pos = np.array([r['pos'] for r in demo_rows]); demo_y = np.array([r['demo_score'] for r in demo_rows])
    summary.append(dict(checkpoint='(demonstrations)', source='+'.join(args.splits), episodes=len(demo_rows),
                        gain=1.0, gain_lo='', gain_hi='', spearman='',
                        **{f'score_{q:g}': round(float(demo_y[demo_pos == q].mean()), 3) if (demo_pos == q).any() else ''
                           for q in POSITIONS}))

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (('per_episode.csv', rows), ('summary.csv', summary)):
        with (args.out / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            writer.writeheader()
            writer.writerows(data)
    print(f'reference slope {ref:.4f} per cm. Wrote {args.out}/per_episode.csv, summary.csv')


if __name__ == '__main__':
    main()
