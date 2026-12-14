"""Measure how the grasp contact seen by the XELA sensors differs between demonstrations and real runs,
to size the tactile contact-strength augmentation (src/tactile_augment.py, docs/rgb_aug_progress.md §7.12).

Why: on the real robot the left grasp produces about a third of the demo contact signal, and the policy
then plans a short right-arm reach (docs §7.12). How hard a gripper squeezes a garment, and how much
fabric it takes, varies with the material, its thickness and the body under it; that is a property of
grasping cloth on a person, not of this sock. So the augmentation range is taken from measurements:

  contact   per gripper and episode: over [close, close+150) take the frame at the 80th percentile of
            |tactile - baseline| (robust to when the contact builds up after the close command);
            d = (tactile - baseline) at that frame, baseline = mean of the first 5 frames (gripper open,
            no contact). |d| is the contact strength, d / |d| the contact pattern over the taxels.
            Ratio = |d| / median demo |d| of the same gripper.
  noise     |tactile - baseline| while the gripper is still open (frames 5 .. close-20) in the demos:
            the floor a scaled-down contact must stay above, so "grasped" stays distinguishable from
            "missed" (the gripper-closing decision must still see contact).
  baseline  per-channel spread of the baseline over demo episodes, and real minus demo, in the units of
            the stored state (sensor counts after Savitzky-Golay).

Usage:
  python src/tactile_alignment.py --online 'output/online/eval_*normal*cm*' --out output/tactile_alignment
"""
import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

GRIPPERS = {  # name: (tactile slice in the 216-d state, gripper-width index, close threshold in m)
    'right': (slice(36, 126), 16, 0.025),   # XELA can0
    'left': (slice(126, 216), 7, 0.010),    # XELA can1
}
WINDOW = 150


def first_below(x, threshold):
    index = np.flatnonzero(x < threshold)
    return int(index[0]) if len(index) else -1


def episode_rows(source, name, states):
    rows = []
    for grip, (sl, width, threshold) in GRIPPERS.items():
        touch = states[:, sl].astype(np.float64)
        base = touch[:5].mean(0)
        close = first_below(states[:, width], threshold)
        row = dict(source=source, episode=name, gripper=grip, close=close, baseline=base)
        if close >= 0 and close + 30 <= len(states):
            devs = touch[close:close + WINDOW] - base
            norms = np.linalg.norm(devs, axis=1)
            k = int(np.argsort(norms)[int(0.8 * (len(norms) - 1))])
            row.update(contact=float(norms[k]), dev=devs[k])
        if close > 25:
            row['noise'] = float(np.percentile(np.linalg.norm(touch[5:close - 20] - base, axis=1), 95))
        rows.append(row)
    return rows


def load_demos(dataset_dir, splits):
    rows = []
    for split in splits:
        d = Path(dataset_dir) / split
        states = np.load(d / 'robot_states.npy', mmap_mode='r')
        lengths = np.diff(np.load(d / 'episode_end.npy'), prepend=0)
        for i, e in enumerate(csv.DictReader((d / 'episodes.csv').open())):
            rows += episode_rows('demo', e['episode'], np.asarray(states[i, :lengths[i]]))
    return rows


def load_online(pattern, min_steps=200):
    rows = []
    for run in sorted(glob.glob(pattern)):
        path = Path(run) / 'inference.csv'
        if not path.is_file():
            continue
        states = pd.read_csv(path, usecols=[f'observed_{i}' for i in range(216)]).to_numpy()
        if len(states) >= min_steps:
            rows += episode_rows('real', Path(run).name, states)
    return rows


def summarize(rows, noise_margin):
    df = pd.DataFrame(rows)
    out = {}
    for grip in GRIPPERS:
        g = df[df.gripper == grip]
        demo = g[(g.source == 'demo') & g.contact.notna()]
        real = g[(g.source == 'real') & g.contact.notna()]
        ref = float(demo.contact.median())
        mean_dir = np.mean(np.stack(demo.dev), 0)
        cos = [float(v @ mean_dir / (np.linalg.norm(v) * np.linalg.norm(mean_dir) + 1e-9)) for v in real.dev]
        noise = float(g[g.source == 'demo'].noise.dropna().median())
        demo_ratio = demo.contact / ref
        real_ratio = real.contact / ref
        bases = np.stack(g[g.source == 'demo'].baseline)
        real_bases = np.stack(g[g.source == 'real'].baseline) if (g.source == 'real').any() else None
        out[grip] = {
            'demo_contact_median': ref,
            'demo_ratio_p10_p90': [float(demo_ratio.quantile(.1)), float(demo_ratio.quantile(.9))],
            'real_ratio_p10_p50_p90': [float(real_ratio.quantile(q)) for q in (.1, .5, .9)] if len(real) else None,
            'real_cosine_to_demo_direction_median': float(np.median(cos)) if cos else None,
            'noise_floor_ratio': noise / ref,
            # Smallest gain that keeps the weakest demo contact (10th percentile) noise_margin x above the floor.
            'gain_floor': float(noise_margin * noise / (demo_ratio.quantile(.1) * ref)),
            'baseline_demo_std_median': float(np.median(bases.std(0))),
            'baseline_real_minus_demo_abs_median': (float(np.median(np.abs(real_bases.mean(0) - bases.mean(0))))
                                                    if real_bases is not None else None),
            'baseline_real_minus_demo_abs_max': (float(np.max(np.abs(real_bases.mean(0) - bases.mean(0))))
                                                 if real_bases is not None else None),
            'n_demo': int(len(demo)), 'n_real': int(len(real)),
        }
    return df, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset_dir', default='dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    p.add_argument('--splits', nargs='+', default=['train', 'test', 'eval'])
    p.add_argument('--online', help='Glob of real runs (output/online/<run>) to compare with')
    p.add_argument('--noise_margin', type=float, default=3.0)
    p.add_argument('--out', type=Path, default=Path('output/tactile_alignment'))
    args = p.parse_args()

    rows = load_demos(args.dataset_dir, args.splits) + (load_online(args.online) if args.online else [])
    df, out = summarize(rows, args.noise_margin)
    args.out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=['baseline', 'dev']).to_csv(args.out / 'per_episode.csv', index=False)
    (args.out / 'summary.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
