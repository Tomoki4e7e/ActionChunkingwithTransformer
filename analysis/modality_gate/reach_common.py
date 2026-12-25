"""Right-arm following (reach gain) of several models on the SAME real scenes (intersection by src/name), with bootstrap intervals and paired
bootstrap differences. usage: reach_common.py label=csv ... -> appends to out/reach_common.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
D = {a.split('=', 1)[0]: pd.read_csv(a.split('=', 1)[1]) for a in sys.argv[1:]}
lines = []
for src in ('real', 'demo_test'):
    keys = None
    for d in D.values():
        k = set(map(tuple, d[d.src == src][['name', 'pos']].astype(str).values)); keys = k if keys is None else keys & k
    keys = sorted(keys); idx = pd.MultiIndex.from_tuples(keys, names=['name', 'pos'])
    S = {m: d[d.src == src].assign(pos=lambda x: x.pos.astype(str)).set_index(['name', 'pos']).score.groupby(level=[0, 1]).mean().reindex(idx) for m, d in D.items()}
    pos = np.array([float(p) for _, p in keys]); rng = np.random.default_rng(0); B = []
    for _ in range(2000):
        i = rng.integers(0, len(pos), len(pos))
        if len(np.unique(pos[i])) > 1: B.append({m: np.polyfit(pos[i], s.values[i], 1)[0] / .1 for m, s in S.items()})
    B = pd.DataFrame(B); lines.append(f'== {src}: {len(keys)} common scenes')
    for m, s in S.items(): lines.append(f'  {m}: gain {np.polyfit(pos, s.values, 1)[0] / .1:.2f} [{B[m].quantile(.025):.2f}, {B[m].quantile(.975):.2f}]')
    ms = list(S)
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            d = B[ms[a]] - B[ms[b]]; lines.append(f'  {ms[a]} - {ms[b]}: {d.mean():+.2f} [{d.quantile(.025):+.2f}, {d.quantile(.975):+.2f}]')
txt = '\n'.join(lines); print(txt); open(Path(__file__).parent / 'out/reach_common.txt', 'a').write(txt + '\n')
