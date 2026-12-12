"""Summary of real-robot runs (output/online/<run>) per model and sock position.

Per run (needs run.json + inference.csv, the sock position as _<pos>cm in the run name):
  steps       recorded control steps (runs < --min_steps are listed but not counted)
  Lclose      first step with the left gripper < 10 mm (-1 = never); Rclose: right < 25 mm
  Lhold/Rhold longest run of frames with a tactile change (vs the first 20 frames) above 2500 (left, can1,
              observed_126-215) / 400 (right, can0, observed_36-125)
  Lgrasp      Lhold >= 100 frames (10 s): the left grasp is held, not just touched (docs §7.5)
  Rgrasp      Rhold >= 20 frames
  proj        left-arm pose at Lclose projected on the train-demo 5 cm -> 15 cm close-pose axis
              (0 = closes where a 5 cm demo closes, 1 = where a 15 cm demo closes; docs §7.7)
  exec_score  executed left-arm trajectory over steps 50-99 on the demo 5 cm -> 15 cm trajectory axis; its
              slope over position / the demo slope is printed per model as exec_gain (docs §7.8; the early
              window t = 0..10 does not separate the models: about 0.55 for all of them)
The model label is the checkpoint path from run.json (run dir + checkpoint name), or --label PATTERN=NAME.

  python src/real_run_summary.py --runs 'output/online/eval_camgeom*' --out output/real_eval/camgeom.csv
"""
import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

LEFT_ARM = list(range(7))
POSITIONS = (5.0, 7.5, 10.0, 12.5, 15.0)


def longest(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def first(x, threshold):
    i = np.flatnonzero(x < threshold)
    return int(i[0]) if len(i) else -1


def demo_reference(dataset_dir):
    root = dataset_dir / 'train'
    S = np.load(root / 'robot_states.npy', mmap_mode='r')
    ends = np.load(root / 'episode_end.npy')
    lengths = np.diff(ends, prepend=0)
    pos = np.array([float(re.search(r'_([0-9.]+)cm', r['episode']).group(1))
                    for r in csv.DictReader((root / 'episodes.csv').open())])
    close_pose = {}
    for p in POSITIONS:
        poses = []
        for i in np.flatnonzero(pos == p):
            c = first(np.asarray(S[i, :lengths[i], 7]) * 1000, 10)
            if c >= 0:
                poses.append(np.rad2deg(np.asarray(S[i, c, LEFT_ARM])))
        close_pose[p] = np.mean(poses, 0)
    traj = {p: np.rad2deg(np.asarray(S[pos == p, 50:100][:, :, LEFT_ARM]).mean(0)) for p in (5.0, 15.0)}

    def exec_score(arm):
        """arm (T >= 100, 7) deg from t = 0: the window of steps 50-99."""
        w = arm[50:100]
        d = traj[15.0] - traj[5.0]
        return float(((w - traj[5.0]) * d).sum() / (d * d).sum())

    demo_scores = [exec_score(np.rad2deg(np.asarray(S[i, :100, :7]))) for i in range(len(pos))]
    return close_pose, exec_score, float(np.polyfit(pos, demo_scores, 1)[0])


def label(ckpt, rules):
    for pattern, name in rules:
        if pattern in ckpt:
            return name
    parts = Path(ckpt).parts
    return '/'.join(parts[-3:-1]) + ':' + Path(ckpt).stem.replace('policy_', '').replace('_seed_0', '')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='+', required=True, help='Run directories or globs')
    parser.add_argument('--dataset_dir', type=Path, default=Path('dataset/prepro_data/sock_regrasping_dataset_v4_rgb'))
    parser.add_argument('--label', nargs='*', default=[], help='PATTERN=NAME: label runs whose ckpt_path contains PATTERN')
    parser.add_argument('--min_steps', type=int, default=200)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    rules = [tuple(r.split('=', 1)) for r in args.label]
    close_pose, exec_score, demo_slope = demo_reference(args.dataset_dir)
    axis = close_pose[15.0] - close_pose[5.0]

    dirs = sorted({Path(d) for pattern in args.runs for d in glob.glob(pattern)})
    rows = []
    for d in dirs:
        m = re.search(r'_([0-9.]+)cm', d.name)
        if not (d / 'run.json').exists() or not (d / 'inference.csv').exists() or m is None:
            continue
        info = json.loads((d / 'run.json').read_text())
        df = pd.read_csv(d / 'inference.csv', usecols=lambda c: c.startswith('observed_'))
        if len(df) == 0:
            continue
        X = df[[f'observed_{i}' for i in range(216)]].to_numpy(dtype=np.float64)
        change = X[:, 36:216] - X[:20, 36:216].mean(0)
        left_change, right_change = np.linalg.norm(change[:, 90:], axis=1), np.linalg.norm(change[:, :90], axis=1)
        L, R = X[:, 7] * 1000, X[:, 16] * 1000
        arm = np.rad2deg(X[:, LEFT_ARM])
        lc = first(L, 10)
        row = dict(run=d.name, model=label(info.get('ckpt_path', ''), rules), pos=float(m.group(1)), steps=len(X),
                   aac=info.get('aac_mode') not in (None, 'off'), Lclose=lc, Rclose=first(R, 25),
                   Lhold=longest(left_change > 2500), Rhold=longest(right_change > 400),
                   proj=round(float((arm[lc] - close_pose[5.0]) @ axis / (axis @ axis)), 3) if lc >= 0 else np.nan,
                   exec_score=round(exec_score(arm), 3) if len(X) >= 100 else np.nan)
        row['Lgrasp'], row['Rgrasp'] = row['Lhold'] >= 100, row['Rhold'] >= 20
        rows.append(row)
    if not rows:
        raise SystemExit('No runs with run.json, inference.csv and _<pos>cm in the name')
    r = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(r.to_string(index=False))
    ok = r[(r.steps >= args.min_steps) & ~r.aac]
    if len(ok):
        print(f'\nCounted runs (>= {args.min_steps} steps, no AAC): grasps / runs per position')
        g = ok.groupby(['model', 'pos']).agg(runs=('run', 'size'), Lgrasp=('Lgrasp', 'sum'), Rgrasp=('Rgrasp', 'sum'),
                                             proj=('proj', 'mean'))
        print(g.round(2).to_string())
        print('\nPer model: far = 10-15 cm; demo proj = 0, 0.13, 0.47, 0.89, 1.0 at 5, 7.5, 10, 12.5, 15 cm')
        for model, part in ok.groupby('model'):
            far = part[part.pos >= 10]
            fit = part.dropna(subset=['exec_score'])
            gain = np.polyfit(fit.pos, fit.exec_score, 1)[0] / demo_slope if fit.pos.nunique() > 1 else np.nan
            print(f'  {model}: runs {len(part)}, far Lgrasp {int(far.Lgrasp.sum())}/{len(far)}, '
                  f'far Rgrasp {int(far.Rgrasp.sum())}/{len(far)}, exec_gain {gain:.2f}')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        r.to_csv(args.out, index=False)
        print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
