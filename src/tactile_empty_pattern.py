"""Remove the empty-close ("finger-on-finger") contact pattern from the tactile of one or both grippers.

Why (docs/residual_tactile_encoder_design.md, 2026-12-18): when a gripper closes on nothing, its two finger pads press on
each other and the XELA sensor reads a contact with one fixed pattern per gripper (right ~8000 counts, left ~4200). An ACT
that does react to "no contact" reads this contact as a grasp. Projecting that one direction out of the contact makes an
empty close look like "no contact", while a sock grasp keeps most of its norm.

The transform is affine and needs no episode baseline:
    x' = x - (x . u - c) u
u = unit empty-close pattern of that gripper from real runs before the test runs, c = mean over the training demonstrations
of (episode baseline . u). It is applied to every state the policy sees, in training (observation and action chunk, before
the normalization statistics and the tactile augmentation), in the offline evaluators and on the robot. A file holds
right_u / right_c and / or left_u / left_c; the grippers in the file are the ones transformed.

  python src/tactile_empty_pattern.py fit       right only, median of the fully closed frames (log/.../right.npz, run ①)
  python src/tactile_empty_pattern.py fit_both  both grippers by one rule (log/.../both.npz): among the fully closed frames
        with contact, the direction shared by the most runs (cos > 0.95), then the median of the matching runs. A plain
        median fails on the left gripper, whose fully closed frames are mostly thin-sock grasps.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

RIGHT = slice(36, 126)        # 216-d state: right gripper tactile (can0)
LEFT = slice(126, 216)        # left gripper tactile (can1)
SIDES = {'right': (RIGHT, 16), 'left': (LEFT, 7)}   # tactile channels, gripper width channel
RIGHT_WIDTH = 16
FILE = 'tactile_empty_pattern.npz'   # name of the copy in a checkpoint folder


class EmptyPattern:
    def __init__(self, path):
        with np.load(path) as data:
            self.sides = {side: (data[f'{side}_u'].astype(np.float64), float(data[f'{side}_c']))
                          for side in SIDES if f'{side}_u' in data}
        if not self.sides:
            raise ValueError(f'{path}: no right_u or left_u')
        for side, (u, _) in self.sides.items():
            if u.shape != (90,) or not np.isclose(np.linalg.norm(u), 1, atol=1e-6):
                raise ValueError(f'{path}: {side}_u must be a 90-d unit vector')

    def apply(self, states):
        """(..., 216) states -> copy with the empty-close pattern removed from the tactile (same dtype)."""
        states = np.asarray(states)
        out = np.array(states, dtype=np.float64, copy=True)   # float64: ~34000 counts per channel
        for side, (u, c) in self.sides.items():
            touch = out[..., SIDES[side][0]]
            out[..., SIDES[side][0]] = touch - ((touch @ u) - c)[..., None] * u
        return out.astype(states.dtype if states.dtype.kind == 'f' else np.float64)


def checkpoint_pattern(ckpt_dir, config):
    """The transform a checkpoint was trained with, or None."""
    if not config.get('tactile_empty_pattern'):
        return None
    return EmptyPattern(os.path.join(ckpt_dir, FILE))


def fit(until, out, dataset_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pretrain_residual_tactile import load_real
    contacts, runs = [], []
    for name, states in load_real(until):
        closed = states[:, RIGHT_WIDTH] < 0.0005
        if closed.sum() >= 10:
            contacts.append(states[closed, RIGHT] - states[:20, RIGHT].mean(0))
            runs.append(name)
    contact = np.concatenate(contacts)
    u = np.median(contact, axis=0)
    u /= np.linalg.norm(u)
    cosine = contact @ u / np.maximum(np.linalg.norm(contact, axis=1), 1)
    train = np.load(os.path.join(dataset_dir, 'train', 'robot_states.npy'), mmap_mode='r')
    baselines = np.stack([np.asarray(train[i, :5, RIGHT], dtype=np.float64).mean(0) for i in range(len(train))])
    projected = baselines @ u
    meta = dict(until=until, runs=len(runs), frames=len(contact), median_norm=float(np.median(np.linalg.norm(contact, axis=1))),
                cosine_median=float(np.median(cosine)), baseline_projection_sd=float(projected.std()), dataset_dir=dataset_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, right_u=u, right_c=projected.mean(), meta=json.dumps(meta))
    print(out, meta)


def shared_direction(vectors, runs, per_run=40, cosine=.95):
    """vectors: (N, 90) contacts, runs: (N,) run ids -> (unit direction shared by the most runs, those runs)."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    ids, rng = np.unique(runs), np.random.default_rng(0)
    pick = np.concatenate([rng.permutation(np.flatnonzero(runs == r))[:per_run] for r in ids])
    share = np.stack([((unit[pick] @ unit[runs == r].T) > cosine).sum(1) >= 10 for r in ids], 1)   # runs with >= 10 such frames
    u = unit[pick[share.sum(1).argmax()]]
    for _ in range(5):      # median of the run medians, so long runs do not dominate
        close = unit @ u > cosine
        members = [r for r in ids if (close & (runs == r)).sum() >= 10]
        u = np.median([np.median(unit[close & (runs == r)], axis=0) for r in members], axis=0)
        u /= np.linalg.norm(u)
    return u, members


def fit_both(until, out, dataset_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pretrain_residual_tactile import load_real
    real = load_real(until)
    train = np.load(os.path.join(dataset_dir, 'train', 'robot_states.npy'), mmap_mode='r')
    arrays, meta = {}, dict(until=until, dataset_dir=dataset_dir)
    for side, (channels, width) in SIDES.items():
        vectors, runs = [], []
        for i, (_, states) in enumerate(real):
            contact = states[:, channels] - states[:20, channels].mean(0)
            keep = (states[:, width] < 0.0005) & (np.linalg.norm(contact, axis=1) > 1500)
            vectors.append(contact[keep])
            runs.append(np.full(keep.sum(), i))
        vectors, runs = np.concatenate(vectors), np.concatenate(runs)
        u, members = shared_direction(vectors, runs)
        close = (vectors @ u) / np.linalg.norm(vectors, axis=1) > .95
        baselines = np.stack([np.asarray(train[i, :5], dtype=np.float64)[:, channels].mean(0) for i in range(len(train))]) @ u
        arrays.update({f'{side}_u': u, f'{side}_c': baselines.mean()})
        meta[side] = dict(runs=len(members), frames=int(close.sum()), closed_frames=len(vectors),
                          norm=float(np.median(np.linalg.norm(vectors[close], axis=1))), baseline_sd=float(baselines.std()))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays, meta=json.dumps(meta))
    print(out, json.dumps(meta, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['fit', 'fit_both'])
    parser.add_argument('--until', default='2026-12-14', help='Last day of real runs used (later runs are test data)')
    parser.add_argument('--out', type=Path, help='[log/tactile_empty_pattern/right.npz or both.npz]')
    parser.add_argument('--dataset_dir', default='dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    args = parser.parse_args()
    folder = Path('log/tactile_empty_pattern')
    if args.command == 'fit':
        fit(args.until, args.out or folder / 'right.npz', args.dataset_dir)
    else:
        fit_both(args.until, args.out or folder / 'both.npz', args.dataset_dir)
