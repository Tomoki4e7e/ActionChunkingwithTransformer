"""Slips in the demonstrations (events.csv): did the demonstrator change the arm motion before opening the gripper?
Prints the time to the opening and, per slipped arm, travel in the 10 steps before / after the onset and the change of the
direction (projection on the direction to the grasp pose; > 0 = back to the grasp pose).
"""
import csv
import numpy as np
import pandas as pd
from detect import HERE, ROOT, SIDES
ARM = {'L': slice(0, 7), 'R': slice(9, 16)}
e = pd.read_csv(HERE / 'events.csv'); e = e[e.src != 'real']
D = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
rows = []
for split in ('train', 'eval', 'test'):
    st = np.load(D / split / 'robot_states.npy', mmap_mode='r'); L = np.diff(np.load(D / split / 'episode_end.npy'), prepend=0)
    names = [r['episode'] for r in csv.DictReader((D / split / 'episodes.csv').open())]
    for x in e[e.src == 'demo_' + split].itertuples():
        i = names.index(x.run); S = np.asarray(st[i, :L[i]], np.float64); a, w = ARM[x.side], SIDES[x.side][1]; t = int(x.onset)
        close = np.flatnonzero((S[1:t + 1, w] < .010) & (S[:t, w] >= .010))[-1] + 1
        n = S[close, a] - S[t, a]; dist = np.linalg.norm(n); n = n / dist; q = min(len(S) - 1, t + int(x.closed_after), t + 40)
        deg = lambda v: np.rad2deg(v) / np.sqrt(7)
        rows.append(dict(split=split, run=x.run[-18:], side=x.side, T=len(S), onset=t, closed_after=int(x.closed_after), dist=deg(dist),
                         before10=deg((S[t, a] - S[t - 10, a]) @ n), after10=deg((S[min(t + 10, q), a] - S[t, a]) @ n), until_open=deg((S[q, a] - S[t, a]) @ n)))
d = pd.DataFrame(rows); d.to_csv(HERE / 'demo_slips.csv', index=False, float_format='%.3g'); print(d.round(1).to_string())
