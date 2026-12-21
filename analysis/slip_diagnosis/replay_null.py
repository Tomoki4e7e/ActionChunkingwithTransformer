"""Null test for the 'held' replacement: controls (no slip) with the tactile of one hand played back from the 20..6
frames before the middle of the hold. Only middle..middle+60 is queried (the rest equals 'actual').

  python analysis/slip_diagnosis/replay_null.py <part> <parts>   (parts run side by side)
"""
import sys

import numpy as np
import pandas as pd
import torch

from replay import CACHE, CKPT, HERE, ROOT, SIDES, Planner, hold, real_episodes

if __name__ == '__main__':
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(2)
    planner = Planner(CKPT, 'cuda')
    c = pd.read_csv(HERE / 'controls.csv')
    for row in c[c.src == 'real'].iloc[part::parts].itertuples():
        e = next(real_episodes(str(ROOT / 'output/online' / row.run)))
        S, middle = e['S'], (int(row.start) + int(row.end)) // 2
        ts = range(middle, min(middle + 60, len(S)))
        images = [e['img'](t) for t in ts]
        base = np.load(CACHE / f'{row.run}__actual.npz')
        for side in SIDES:
            X = hold(S, middle, SIDES[side][0])
            chunk = base['chunk'].copy()
            chunk[ts.start:ts.stop] = planner(list(X[ts.start:ts.stop]), images)[..., :18]
            np.savez(CACHE / f'{row.run}__null{side}.npz', chunk=chunk, seen=base['seen'])
