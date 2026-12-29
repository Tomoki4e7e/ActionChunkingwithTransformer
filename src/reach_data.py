"""Successful demos split by day and trial for the JEPA and the contact model of the re-reach control.

  fit    ACT training demos of 12-04, 12-07 and 12-08         weights / expected contact
  stop   ACT training demos of 12-03 (a day not in fit)       early stopping, contact thresholds
  calib  the `eval` split (12-03, not seen by ACT)            error scale per prediction horizon
  test   the `test` split (not seen by ACT, no use above)     reported results
A demo is one trial and belongs to one set. Demos whose first close of either hand holds nothing are left out. No robot
run is read here: robot misses and regrasps are for evaluation only."""
from pathlib import Path

import numpy as np

from reach_set_eval import contact_label
from rereach import SIDES
from residual_tactile import load_demos

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
PATTERNS = ROOT / 'log/tactile_empty_pattern/both.npz'
CKPT = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
HELD_OUT_DAY = '2026-12-03'
SETS = ('fit', 'stop', 'calib', 'test')
REACH = 90      # steps before the first close taken as the reach


def set_of(split, episode):
    if split == 'train':
        return 'stop' if episode.startswith(HELD_OUT_DAY) else 'fit'
    return {'eval': 'calib', 'test': 'test'}[split]


def closes(states, side, patterns, below=.025, above=.035):
    """[(close, reopening or end, contact label)] of one hand; the label uses the touch 8-22 steps after the close"""
    width, touch = states[:, SIDES[side]['width']], states[:, SIDES[side]['touch']]
    touch, out, k = touch - touch[:5].mean(0), [], 0
    while True:
        c = np.flatnonzero((width[k + 1:] < below) & (width[k:-1] >= below))
        if not len(c):
            return out
        c = k + 1 + int(c[0])
        e = np.flatnonzero(width[c:] > above)
        e = c + int(e[0]) if len(e) else len(width)
        window = touch[c + 8:min(c + 23, e)]
        out.append((c, e, contact_label(window.mean(0), patterns[f'{side}_u']) if len(window) else 'short'))
        if e >= len(width) - 1:
            return out
        k = e


def demos():
    """[dict(name, split, index, set, states (T, 216) smoothed as on the robot, first = {side: close step})]"""
    with np.load(PATTERNS) as z:
        patterns = {k: z[k] for k in ('left_u', 'right_u')}
    out, dropped = [], []
    for split in ('train', 'eval', 'test'):
        for index, (name, states) in enumerate(load_demos(DATASET, split)):
            name = name.split('/')[-1]
            first = {side: (closes(states, side, patterns) or [(None, None, 'none')])[0] for side in SIDES}
            if any(v[2] != 'grasp' for v in first.values()):
                dropped.append(name)
                continue
            out.append(dict(name=name, split=split, index=index, set=set_of(split, name), states=states,
                            first={s: v[0] for s, v in first.items()}, reopen={s: v[1] for s, v in first.items()}))
    return out, dropped


def reach(first, side):
    """First and last step of the first reach of a hand"""
    return max(0, first[side] - REACH), first[side]
