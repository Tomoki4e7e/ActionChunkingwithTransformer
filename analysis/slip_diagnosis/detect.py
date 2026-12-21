"""Find cloth slips during the pull in recorded runs and demonstrations: the gripper stays closed, but the contact that
is not the finger-on-finger pattern is lost.

Contact of a gripper = tactile - mean of its first 5 frames, with the empty-close pattern projected out
(log/tactile_empty_pattern/both.npz); its norm is c(t) (3-frame median). Slip at the first t such that
  the gripper is closed (observed width < 25 mm) from t-20 to t+10,
  held before:  median c(t-20..t-6) >= HELD counts
  lost after:   median c(t+3..t+10) <= LOST * the value before
  pull:         the other gripper is closed at t as well, t is >= 25 steps after the closes of both (the closing
                transient is over)
onset = last frame before t+3 at which c is still >= 80 % of the value before.
Controls: both grippers closed, contact held (>= HELD, never below 60 % of its plateau) for >= 80 steps.

  python analysis/slip_diagnosis/detect.py            -> events.csv, controls.csv
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PATTERN = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
SIDES = {'L': (slice(126, 216), 7, 'left'), 'R': (slice(36, 126), 16, 'right')}
HELD, LOST, CLOSED = 1500., .35, .025


def contact(S, side):
    tac, _, key = SIDES[side]
    C = np.asarray(S[:, tac], np.float64)
    C = C - C[:5].mean(0)
    u = PATTERN[f'{key}_u']
    return median_filter(np.linalg.norm(C - np.outer(C @ u, u), axis=1), 3), np.linalg.norm(C, axis=1)


def closed_since(width):
    out = np.zeros(len(width), int)
    for t in range(len(width)):
        out[t] = out[t - 1] + 1 if t and width[t] < CLOSED else int(width[t] < CLOSED)
    return out


def scan(S):
    c = {s: contact(S, s)[0] for s in SIDES}
    held = {s: closed_since(S[:, SIDES[s][1]]) for s in SIDES}
    T, events = len(S), []
    for side in SIDES:
        other = 'R' if side == 'L' else 'L'
        x = c[side]
        for t in range(45, T - 11):
            if held[side][t] < 45 or held[other][t] < 25 or (S[t:t + 11, SIDES[side][1]] >= CLOSED).any():
                continue
            before = np.median(x[t - 20:t - 5])
            if before >= HELD and np.median(x[t + 3:t + 11]) <= LOST * before:
                window = np.arange(t - 20, t + 3)
                onset = int(window[x[t - 20:t + 3] >= .8 * before].max())
                closed_after = 0
                while onset + closed_after < T and S[onset + closed_after, SIDES[side][1]] < CLOSED:
                    closed_after += 1
                both_after = 0
                while onset + both_after < T and held['L'][onset + both_after] and held['R'][onset + both_after]:
                    both_after += 1
                events.append(dict(side=side, onset=onset, before=before, after=np.median(x[t + 3:t + 11]),
                                   closed_after=closed_after, both_closed_after=both_after, since_close=held[side][onset],
                                   other_contact=np.median(c[other][onset - 5:onset + 10]),
                                   width_before_mm=1000 * np.median(S[t - 20:t - 5, SIDES[side][1]]), width_after_mm=1000 * np.median(S[t + 3:t + 11, SIDES[side][1]])))
                break
    both = np.minimum(held['L'], held['R'])
    control = None
    if not events and both.max() >= 105:
        end = int(np.argmax(both >= both.max()))
        start = end - both.max() + 1 + 25
        w = slice(start, end - 5)
        if all(np.median(c[s][w]) >= HELD and c[s][w].min() > .6 * np.median(c[s][w]) for s in SIDES):
            control = dict(start=start, end=end - 5, contact_L=np.median(c['L'][w]), contact_R=np.median(c['R'][w]))
    return events, control


def recorded():
    for run in sorted(glob.glob(str(ROOT / 'output/online/eval_*'))):
        run = Path(run)
        meta = run / 'run.json'
        if not meta.is_file() or not (run / 'inference.csv').is_file() or not (run / 'inputs').is_dir():
            continue
        meta = json.loads(meta.read_text())
        if meta.get('started', '') < '2026-12-15T12':      # joint_6 driven (docs/real_robot_sceneshift.md)
            continue
        S = pd.read_csv(run / 'inference.csv', usecols=[f'observed_{i}' for i in range(216)]).to_numpy(np.float32)
        if len(S) >= 200:
            yield 'real', run.name, S, dict(ckpt=meta['ckpt_path'].split('sock_v4/')[-1], started=meta['started'], binary=meta.get('binary_gripper'), gagg=meta.get('gripper_agg_weight'))


def demos():
    d = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
    for split in ('train', 'eval', 'test'):
        if not (d / split / 'robot_states.npy').is_file():
            continue
        states = np.load(d / split / 'robot_states.npy', mmap_mode='r')
        lengths = np.diff(np.load(d / split / 'episode_end.npy'), prepend=0)
        for i, e in enumerate(csv.DictReader((d / split / 'episodes.csv').open())):
            yield 'demo_' + split, e['episode'], np.asarray(states[i, :lengths[i]], np.float32), {}


if __name__ == '__main__':
    events, controls, n = [], [], {}
    for source in (recorded(), demos()):
        for src, name, S, meta in source:
            n[src] = n.get(src, 0) + 1
            found, control = scan(S)
            events += [dict(src=src, run=name, T=len(S), **e, **meta) for e in found]
            if control:
                controls.append(dict(src=src, run=name, T=len(S), **control, **meta))
    e, c = pd.DataFrame(events), pd.DataFrame(controls)
    e.to_csv(HERE / 'events.csv', index=False, float_format='%.1f')
    c.to_csv(HERE / 'controls.csv', index=False, float_format='%.1f')
    print('episodes', n)
    print('events', e.groupby('src').size().to_dict(), 'controls', c.groupby('src').size().to_dict())
    pd.set_option('display.width', 250, 'display.max_rows', 200, 'display.max_columns', 30)
    print(e.drop(columns=['ckpt', 'started', 'T']).round(1).to_string())
    print(c[c.src == 'real'].drop(columns=['ckpt', 'started']).round(0).to_string())
