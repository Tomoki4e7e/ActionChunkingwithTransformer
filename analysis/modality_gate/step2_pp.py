"""Step 2 also for P+ (PP), Pw and the hand split (stage-1 models, out_xform): open at any horizon, any frame k = 0..15, image
frozen at the close and recorded. -> appended to out_xform/step23.txt"""
import os
os.environ['EMPTY_XFORM'] = '1'
import json
import numpy as np, pandas as pd, torch
import stage1 as S, pplus as PL
tr, norm, tg, *_, dims, idx = PL.setup(); m2 = PL.loader(dims); m1 = S.load_models(dims, json.load(open(S.OUT / 'G_lambda.json'))['lam'])
rb = S.robot_split(); n = len(rb['k']); si = (rb['side'] == 'R').astype(int); p5 = PL.robot_index(n)
i0 = np.flatnonzero(rb['k'] == 0); blk = np.maximum(np.searchsorted(i0, np.arange(n), 'right') - 1, 0)
out = []
for img in ('recorded', 'frozen'):
    X = dict(rb['X'])
    if img == 'frozen': X['image'] = rb['X']['image'][np.where(rb['k'] >= 0, i0[blk], np.arange(n))]
    Xr, Yr = norm(X), tg(X)
    for kind in ('PP', 'Pw', 'hand'):
        res = []
        for seed in S.SEEDS:
            _, _, lg, _ = PL.predict(m2, kind, seed, Xr, Yr, p5) if kind != 'hand' else S.predict(m1, kind, seed, Xr)
            p = 1 - torch.sigmoid(lg).cpu().numpy()[np.arange(n), si]
            d = pd.DataFrame(dict(run=rb['run'], side=rb['side'], mode=rb['mode'], o=(p > .5).any(1) & (rb['k'] >= 0)))
            g = d.groupby(['run', 'side', 'mode']).o.any().reset_index().groupby('mode').o.sum(); res.append('/'.join(str(int(g.get(m, 0))) for m in ('miss', 'ctrl', 'real')))
        out.append(f'  {kind:7s} image {img:8s}: {res}')
txt = '\n'.join(out); print(txt)
with open(S.OUT / 'step23.txt', 'a') as f: f.write('\nstep 2, also P+ (PP), Pw, hand split:\n' + txt + '\n')
