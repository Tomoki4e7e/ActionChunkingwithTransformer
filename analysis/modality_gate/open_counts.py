"""Opening predicted on the robot scenes at one time point for every variant (stage 1 / 1b models of out/ or out_xform/).
p(open at t+20) > 0.5 at k = 10 steps (1 s) after the close, and the stage-1 measure (mean over k = 6..15); median over seeds.
  [EMPTY_XFORM=1] python open_counts.py   -> <out>/open_counts.csv"""
import json
import numpy as np, pandas as pd, torch
import stage1 as S, pplus as PL
tr, norm, tg, *_, dims, idx = PL.setup(); lam = json.load(open(S.OUT / 'G_lambda.json'))['lam']
m1 = S.load_models(dims, lam); m2 = PL.loader(dims)
rb = S.robot_split()
import os
FROZEN = os.environ.get('FROZEN_IMAGE') == '1'      # image of every frame = the image at the close (k = 0), as in ④'s rollout
if FROZEN:
    i0 = np.flatnonzero(rb['k'] == 0); blk = np.searchsorted(i0, np.arange(len(rb['k'])), 'right') - 1; blk = np.maximum(blk, 0)
    src = np.where(rb['k'] >= 0, i0[blk], np.arange(len(rb['k']))); rb['X']['image'] = rb['X']['image'][src]
Xr = norm(rb['X']); Yr = tg(rb['X']); p5 = PL.robot_index(len(rb['k'])); si = (rb['side'] == 'R').astype(int); rows = []
for kind in ('concat', 'alone_ltouch', 'alone_rtouch', 'P', 'Pw', 'PP', 'hand'):
    for seed in S.SEEDS:
        mu, v, lg, w = PL.predict(m2, kind, seed, Xr, Yr, p5) if kind in ('Pw', 'PP') else S.predict(m1, kind, seed, Xr)
        p = 1 - torch.sigmoid(lg).cpu().numpy()[np.arange(len(si)), si, 2]
        d = pd.DataFrame(dict(run=rb['run'], side=rb['side'], mode=rb['mode'], k=rb['k'], p=p))
        at3 = d[d.k == 3].assign(o=lambda x: x.p > .5).groupby('mode').o.sum(); at10 = d[d.k == 10].assign(o=lambda x: x.p > .5).groupby('mode').o.sum()
        mean = d[d.k >= 6].groupby(['run', 'side', 'mode']).p.mean().reset_index().assign(o=lambda x: x.p > .5).groupby('mode').o.sum()
        rows.append(dict(kind=kind, seed=seed, **{f'{m}_k3': int(at3.get(m, 0)) for m in ('miss', 'real', 'ctrl')}, **{f'{m}_k10': int(at10.get(m, 0)) for m in ('miss', 'real', 'ctrl')}, **{f'{m}_k6_15': int(mean.get(m, 0)) for m in ('miss', 'real', 'ctrl')}))
t = pd.DataFrame(rows); s = t.groupby('kind', sort=False).median(numeric_only=True).drop(columns='seed').astype(int)
s.to_csv(S.OUT / ('open_counts_frozen.csv' if FROZEN else 'open_counts.csv')); print('transform' if S.XFORM else 'raw touch', 'image frozen at the close' if FROZEN else 'recorded image', '(miss / ctrl of 45, real of 25)'); print(s.to_string())
