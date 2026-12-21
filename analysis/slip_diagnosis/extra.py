"""Threshold-free lag and the peak of the prediction residual after the slip (slip_mid / slip_end against null controls).
  half     steps after t0 until the raw plan (1 s ahead) / the command first reaches half of its own peak in the window
  resid    peak in t0..t0+15 of the RMS tactile (torque) residual of that hand over its median in t0-30..t0-5, for the
           chunk queried 1 and 10 steps earlier
  python analysis/slip_diagnosis/extra.py -> extra.csv
"""
from multiprocessing import Pool
import numpy as np
import pandas as pd
from analyze import CACHE, HERE, PRE, TAC, sigma_demo

def one(a):
    run, kind, side, t0, valid, sigma, s = a
    z = np.load(CACHE / f'{run}__actual.npz'); sensor, seen = z['sensor'].astype(np.float32), z['seen'][:, 18:]
    out = dict(run=run, kind=kind, side=side)
    for n, i in (('raw10', 1), ('cmd', 3)):
        x = s[i][PRE:PRE + valid]
        out[f'half_{n}'], out[f'peak_{n}'] = int(np.flatnonzero(x >= x.max() / 2)[0]), x.max()
    for name, c in (('tac', slice(TAC[side].start - 18, TAC[side].stop - 18)), ('tq', slice(0, 9) if side == 'L' else slice(9, 18))):
        for lag in (1, 10):
            e = np.sqrt((((sensor[:-lag, lag - 1, c] - seen[lag:, c]) / sigma[lag - 1, c]) ** 2).mean(1)); e = np.r_[np.full(lag, np.nan), e]
            out[f'{name}{lag}'] = e[t0:t0 + 16].max() / np.nanmedian(e[t0 - 30:t0 - 5])
    return out

if __name__ == '__main__':
    m = pd.read_csv(HERE / 'metrics.csv', keep_default_na=False, na_values=['']); m = m[m.kind.isin(['slip_mid', 'slip_end', 'null', 'synthetic'])]
    sigma, series = sigma_demo(), np.load(HERE / 'series.npz')
    jobs = [(r.run, r.kind, r.side, int(r.t0), int(r.valid), sigma, series[f'{r.run}|{r.kind}|{r.side}|same']) for r in m.itertuples()]
    with Pool(8) as p:
        d = pd.DataFrame(p.map(one, jobs, chunksize=6))
    d.to_csv(HERE / 'extra.csv', index=False, float_format='%.4g')
    pd.set_option('display.width', 220)
    print(d.groupby('kind').median(numeric_only=True).round(2).to_string())
    print(d[d.kind == 'null'].quantile(.9, numeric_only=True).round(2).to_string())
    print(d[d.kind == 'slip_mid'].round(2).to_string())
    from scipy.stats import mannwhitneyu
    x = m.merge(d, on=['run', 'kind', 'side'])
    for s in 'LR':
        q = x[x.side == s]; a, b = q[q.kind == 'slip_mid'], q[q.kind == 'null']
        print(s, {k: round(mannwhitneyu(a[k], b[k]).pvalue, 3) for k in ('same_raw10', 'same_travel_ratio', 'tac10', 'tac1')})
