"""While the gripper is open after an empty close (r1 / r2 runs with an empty first close): where does each raw chunk plan the next
close, relative to the pose of the missed close, against where the robot closed next? deg RMS over the 7 arm joints."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/slip_diagnosis')]
from regrasp_reach_eval import Planner, real_episodes
from replay import CKPT
torch.set_num_threads(4)
planner = Planner(CKPT, 'cuda'); ARM = {'L': slice(0, 7), 'R': slice(9, 16)}; W = {'L': 7, 'R': 16}
rms = lambda x: np.rad2deg(np.sqrt((x ** 2).mean(-1)))
d = pd.read_csv(HERE / 'closes.csv', keep_default_na=False, na_values=['']); rows = []
for (run, side), g in d[d.run.str.contains('kr')].groupby(['run', 'side']):
    if g.label.iloc[0] != 'empty': continue
    e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); S, a, w = e['S'], ARM[side], W[side]; c = g.close.tolist()
    for i in range(len(c) - 1):
        ts = list(range(c[i] + int(g.held.iloc[i]), c[i + 1] - 3))
        z = planner([S[t] for t in ts], [e['img'](t) for t in ts])[..., :18]
        poses = []
        for q in z:
            k = np.flatnonzero(q[:, w] < .025)
            if len(k): poses.append(q[k[0], a])
        if not poses: continue
        delta = np.array(poses) - S[c[i], a]; done = S[c[i + 1], a] - S[c[i], a]; m = delta.mean(0)
        rows.append(dict(run=run, side=side, n=i + 1, opt=run[6:8], chunks=len(ts), closing=len(poses) / len(ts), plan=np.median(rms(delta)), plan_mean=rms(m), done=rms(done),
                         early=np.median(rms(delta[:10])), late=np.median(rms(delta[-8:])), cos=m @ done / np.linalg.norm(m) / np.linalg.norm(done)))
r = pd.DataFrame(rows); r.to_csv(HERE / 'plan_vs_done.csv', index=False, float_format='%.3g'); r['which'] = np.where(r.n == 1, 'first', 'later')
print(r[r.n <= 3].round(2).to_string()); print(r.groupby(['opt', 'which'])[['closing', 'plan', 'plan_mean', 'early', 'late', 'done', 'cos']].median().round(2).assign(n=r.groupby(['opt', 'which']).size()).to_string())
