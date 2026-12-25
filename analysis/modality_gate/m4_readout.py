"""④ scored with the pre-check readout (README, exploratory step 1): one plan per frame, no ensembling, no closed loop.
-> out_xform/m4_readout.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'analysis/progress_act'), str(ROOT / 'src'), str(ROOT / 'analysis/miss_regrasp_eval')]
import evaluate as E
from regrasp_reach_eval import real_episodes
torch.set_num_threads(3)
C4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
p = E.Policy(C4); z = np.load(HERE / 'cache/robot.npz'); W = {'L': 7, 'R': 16}; rows = []; cache = {}
for i0 in np.flatnonzero(z['k'] == 0):
    run, side, mode = str(z['run'][i0]), str(z['side'][i0]), str(z['mode'][i0]); c = int(z['close'][i0])
    if run not in cache: cache = {run: next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')))}
    e = cache[run]
    for k in (3, 10):
        st = z['S'][i0 + k][None].astype(np.float32)          # recorded state, touch replaced for 'miss' (features.py)
        for img_name, t_img in (('recorded', c + k), ('frozen', c)):
            ch = p(st, [e['img'](t_img)])[0]                    # (50, 18) physical units
            w = ch[:, W[side]]
            rows.append(dict(run=run, side=side, mode=mode, k=k, image=img_name, open_at20=bool(w[20] > .035), open_any=bool((w > .035).any()), w20=float(w[20]), wmax=float(w.max()), first=int(np.argmax(w > .035)) if (w > .035).any() else -1, n_open=int((w > .035).sum())))
d = pd.DataFrame(rows); d.to_csv(HERE / 'out_xform/m4_readout.csv', index=False)
t = d.groupby(['image', 'k', 'mode'])[['open_at20', 'open_any']].sum().astype(int).unstack('mode')
txt = '④, one plan, open = commanded width > 0.035 m (counts; miss / ctrl of 45, real of 25)\n' + t.to_string()
op = d[d.open_any & (d['mode'] == 'miss')]; txt += '\nsynthetic misses that open in the chunk: first open step median %d [%d-%d], open steps median %d of 50, max width median %.3f m' % (op['first'].median(), op['first'].quantile(.1), op['first'].quantile(.9), op.n_open.median(), op.wmax.median())
print(txt); (HERE / 'out_xform/m4_readout.txt').write_text(txt + '\n')
