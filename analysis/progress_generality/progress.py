"""How well does time progress t/T describe the task? Demonstrations (train+eval+test): t/T at the left close, right close and release,
by sock position; and how much progress depends on position / on the phase lengths."""
import csv, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; rows = []
A = {'L': slice(0, 7), 'R': slice(9, 16)}
for sp in ('train', 'eval', 'test'):
    st = np.load(D / sp / 'robot_states.npy', mmap_mode='r'); L = np.diff(np.load(D / sp / 'episode_end.npy'), prepend=0)
    for i, e in enumerate(csv.DictReader((D / sp / 'episodes.csv').open())):
        S = np.asarray(st[i, :L[i], :18], np.float64); T = len(S); f = lambda c: int(np.flatnonzero(c)[0]) if c.any() else -1
        l, r = f(S[:, 7] < .025), f(S[:, 16] < .025)
        if min(l, r) < 0: continue
        both = max(l, r); closed = (S[:, 7] < .025) & (S[:, 16] < .025); o = f(~closed[both:]); rel = both + o if o > 0 else T - 1
        n = lambda s, w: int(((S[1:, w] < .025) & (S[:-1, w] >= .025)).sum())
        path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S[:, np.r_[0:7, 9:16]], axis=0), axis=1))]
        rows.append(dict(split=sp, pos=float(re.search(r'([\d.]+)cm', e['episode']).group(1)), T=T, Lclose=l, Rclose=r, release=rel, pull=rel - both, l_=l / T, r_=r / T, rel_=rel / T, nL=n('L', 7), nR=n('R', 16),
                         l_path=path[l] / path[-1], r_path=path[r] / path[-1], rel_path=path[rel] / path[-1]))
d = pd.DataFrame(rows); d.to_csv(ROOT / 'analysis/progress_generality/progress.csv', index=False, float_format='%.3f')
print(len(d)); print(d[['T', 'Lclose', 'Rclose', 'release', 'pull', 'l_', 'r_', 'rel_', 'r_path', 'rel_path']].describe(percentiles=[.05, .5, .95]).round(2).to_string())
print(d.groupby('pos')[['T', 'l_', 'r_', 'rel_']].agg(['median', 'std']).round(2).to_string()); print('closes per episode L', d.nL.value_counts().to_dict(), 'R', d.nR.value_counts().to_dict(), 'right before left', (d.Rclose < d.Lclose).sum())
g = np.linspace(0, 1, 101); lab = np.array([[0 if x < a else 1 if x < b else 2 if x < c else 3 for x in g] for a, b, c in d[['l_', 'r_', 'rel_']].to_numpy()])
mixed = np.array([np.bincount(lab[:, j], minlength=4).max() / len(d) for j in range(101)]); print('t/T where < 90 % of the demos are in the same phase', g[mixed < .9].round(2)); print('share of the scale', (mixed < .9).mean().round(2))
print('--- single close per hand only'); s = d[(d.nL == 1) & (d.nR == 1)]; print(len(s), 'by split', s.split.value_counts().to_dict(), 'of', d.split.value_counts().to_dict())
print(s[['l_', 'r_', 'rel_', 'pull']].describe(percentiles=[.05, .5, .95]).round(2).to_string())
lab = np.array([[0 if x < a else 1 if x < b else 2 if x < c else 3 for x in g] for a, b, c in s[['l_', 'r_', 'rel_']].to_numpy()]); mixed = np.array([np.bincount(lab[:, j], minlength=4).max() / len(s) for j in range(101)]); print('mixed share', (mixed < .9).mean().round(2), 'range', g[mixed < .9][[0, -1]].round(2))
