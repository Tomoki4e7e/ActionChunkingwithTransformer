"""Offsets gripper - opening at the closes: demonstrations / real grasps / real empty closes, and the direction of the later tries."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
d = pd.read_csv(HERE / 'offsets.csv')
d['dx'], d['dy'] = d.grip_x - d.open_x, d.grip_y - d.open_y       # px, + = right / below the opening in the image
print('side of the arms in the image: mean gripper x', d[d.src == 'demo_train'].groupby('side').grip_x.mean().round(0).to_dict())
def auc(a, b): return np.mean([(x > b).mean() + .5 * (x == b).mean() for x in a])
rng = np.random.default_rng(0)
for s in 'LR':
    e = d[d.side == s]; ref = e[e.src == 'demo_train'][['dx', 'dy']].to_numpy(); mu, P = ref.mean(0), np.linalg.inv(np.cov(ref.T))
    maha = lambda x: np.sqrt(np.einsum('ij,jk,ik->i', x - mu, P, x - mu))
    f = e[(e.src == 'real') & (e.n == 1)]; print(s, 'demo mean', mu.round(1), 'sd', ref.std(0).round(1), '95% maha demo_test', np.quantile(maha(e[e.src == 'demo_test'][['dx', 'dy']].to_numpy()), .95).round(2))
    g, m = f[f.label == 'grasp'], f[f.label == 'empty']
    for n, x in (('grasp', g), ('empty', m)): print('  real first', n, len(x), 'dx', x.dx.median().round(1), 'dy', x.dy.median().round(1), 'maha', np.median(maha(x[['dx', 'dy']].to_numpy())).round(2))
    for k in ('dx', 'dy'): print('   AUC', k, round(auc(m[k].to_numpy(), g[k].to_numpy()), 2), end='')
    a, b = maha(m[['dx', 'dy']].to_numpy()), maha(g[['dx', 'dy']].to_numpy()); boot = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(500)]
    print('   AUC maha', round(auc(a, b), 2), 'CI', np.quantile(boot, [.025, .975]).round(2))
    for t, h in (('natural (normal runs)', f[f.run.str.contains('normal')]), ('missL/R runs', f[~f.run.str.contains('normal')])): print('   ', t, h.label.value_counts().to_dict(), 'dy empty/grasp', h[h.label == 'empty'].dy.median().round(1), h[h.label == 'grasp'].dy.median().round(1))
q = d[(d.src == 'real') & d.run.str.contains('kr')]
print('re-closes after an empty first close: offset from the demonstrated mean (px)')
for (run, s), g in q.groupby(['run', 'side']):
    if g.label.iloc[0] != 'empty': continue
    mu = d[(d.src == 'demo_train') & (d.side == s)][['dx', 'dy']].mean().to_numpy()
    print(run, s, ' '.join(f'({x:+.0f},{y:+.0f})' for x, y in (g[['dx', 'dy']].to_numpy() - mu)[:8]))
# where the arm goes while open after the first empty close: along / against the approach of the last 1 / 2 / 3 s, joint space and image
c = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=['']); fit = np.load(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz', allow_pickle=True)
print('arm motion while open (robot): projection on the way back to the pose 1.5 / 3 s before the FIRST close (deg RMS), and gripper motion in the image (px)')
for (run, s), g in c[c.run.str.contains('kr')].groupby(['run', 'side']):
    if g.label.iloc[0] != 'empty': continue
    S = pd.read_csv(ROOT / 'output/online' / f'eval_{run}' / 'inference.csv', usecols=[f'observed_{i}' for i in range(18)]).to_numpy(); a = {'L': slice(0, 7), 'R': slice(9, 16)}[s]; arm = {'L': 'left', 'R': 'right'}[s]
    k0 = g.close.iloc[0]; res = []
    for i in range(min(4, len(g) - 1)):
        k, o, nx = g.close.iloc[i], g.close.iloc[i] + g.held.iloc[i], g.close.iloc[i + 1]; move = S[o:nx, a] - S[k, a]
        far = np.linalg.norm(move, axis=1).argmax(); row = []
        for lag in (15, 30):
            to = S[k0 - lag, a] - S[k, a]; row.append(np.rad2deg(move[far] @ to / np.linalg.norm(to)) / np.sqrt(7))
        px = fit[f'J_{arm}'] @ move[far]; res.append(f'[{row[0]:+.1f} {row[1]:+.1f} | {px[0]:+.0f},{px[1]:+.0f}px]')
    print(run, s, ' '.join(res))
