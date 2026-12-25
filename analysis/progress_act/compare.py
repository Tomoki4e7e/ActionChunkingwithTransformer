"""Paired comparison of evaluated policies: python compare.py <reference> <other> [...] (names in out/). Rollouts of token policies: config `tokens`."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
O = Path(__file__).resolve().parent / 'out'; rng = np.random.default_rng(0); ref = sys.argv[1]
def roll(n): d = pd.read_csv(O / f'{n}_rollout.csv'); return d[d.config.isin(['plain', 'tokens'])]
ci = lambda x: '%+.2f [%+.2f, %+.2f]' % (np.mean(x), *np.percentile([rng.choice(x, len(x)).mean() for _ in range(4000)], [2.5, 97.5]))
for n in sys.argv[2:]:
    print(f'== {n} against {ref}'); m = roll(ref).merge(roll(n), on=['run', 'side', 'mode'])
    for md, g in m.groupby('mode'):
        for what, a, b in (('back', g.back_x >= .3, g.back_y >= .3), ('open', g.open_x >= 0, g.open_y >= 0)): print(f'{md:5s} {what}: {a.sum()} -> {b.sum()} of {len(g)}  (gained {(b & ~a).sum()}, lost {(a & ~b).sum()})')
    a, b = (pd.read_csv(O / f'{k}_demos.csv').groupby(['ep', 'hands'])[['arm_deg', 'grip_wrong']].mean() for k in (ref, n)); d = (b - a).unstack()
    for h in (0, 1, 2): print(f'demo arm error, {h} hands holding (deg per demo)', ci(d['arm_deg'][h].dropna().values))
    a, b = (pd.read_csv(O / f'{k}_reach.csv') for k in (ref, n)); m = a.merge(b, on=['src', 'name', 'pos'])
    for s, g in m.groupby('src'):
        gain = lambda q, c: np.polyfit(q.pos, q[c], 1)[0] / .1; bo = []
        for _ in range(2000):
            q = g.iloc[rng.integers(0, len(g), len(g))]
            if q.pos.nunique() > 1: bo.append(gain(q, 'score_y') - gain(q, 'score_x'))
        print(f"{s} reach gain {gain(g, 'score_x'):.2f} -> {gain(g, 'score_y'):.2f}, difference 95 % [{np.percentile(bo, 2.5):+.2f}, {np.percentile(bo, 97.5):+.2f}]; left reopens {g.L_reopen_x.mean():.1%} -> {g.L_reopen_y.mean():.1%}")
