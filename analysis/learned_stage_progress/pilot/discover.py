"""Stage discovery without contact labels by segmentation: every train demo is cut into K consecutive stages shared by all demos (hard EM; Gaussian per stage,
diagonal variance per stage = how much each modality matters there), and a 2-state mixture on the log touch norm per hand (learned contact level instead of 1.0 kcount).
Boundaries are found per episode offline (Viterbi). Compared with the contact events on the 22 held-out normal demos."""
import sys; sys.path.insert(0, '../../progress_encoder')
from pathlib import Path
import numpy as np
from sklearn.mixture import GaussianMixture
from evaluate import E, HERE, kind
from segment import closes, holds, stages
tr, te = np.flatnonzero(kind == 'train'), np.flatnonzero(kind == 'normal')
raw = {'image': [e['image'] for e in E], 'joint': [e['joint'] for e in E], 'torque': [e['torque'] for e in E], 'touch': [np.stack([np.log(.1 + np.linalg.norm(e['touch'][:, c], axis=1)) for c in (slice(0, 90), slice(90, 180))], 1) for e in E]}
F = {}
for m, x in raw.items():
    A = np.concatenate([x[i] for i in tr]); mu, sd = A.mean(0), A.std(0) + 1e-3; V = np.linalg.svd(((A - mu) / sd)[::4], full_matrices=False)[2][:min(8, A.shape[1])]; B = ((A - mu) / sd) @ V.T; w = np.sqrt((B ** 2).mean(0).sum()); F[m] = [((y - mu) / sd) @ V.T / w for y in x]     # every modality has total variance 1
def cut(ll):      # best K consecutive segments
    T, K = ll.shape; cs = np.vstack([np.zeros(K), np.cumsum(ll, 0)]); best = np.full((K, T + 1), -np.inf); arg = np.zeros((K, T + 1), int); best[0] = cs[:, 0]; best[0, 0] = -np.inf
    for k in range(1, K):
        v = best[k - 1] - cs[:, k]; run, a = -np.inf, 0
        for t in range(1, T + 1):
            if v[t - 1] > run: run, a = v[t - 1], t - 1
            best[k, t], arg[k, t] = run + cs[t, k], a
    b, t = [], T
    for k in range(K - 1, 0, -1): t = arg[k, t]; b.append(t)
    return b[::-1]
for mods in (('image', 'joint', 'torque', 'touch'), ('image',), ('joint',), ('torque',), ('touch',), ('torque', 'touch')):
    for K in (4, 6):
        X = [np.concatenate([F[m][i] for m in mods], 1) for i in range(len(E))]; bd = {i: np.linspace(0, len(X[i]), K + 1).astype(int)[1:-1].tolist() for i in tr}
        for _ in range(25):
            lab = {i: np.searchsorted(bd[i], np.arange(len(X[i])), side='right') for i in tr}; A, L = np.concatenate([X[i] for i in tr]), np.concatenate([lab[i] for i in tr]); mu = np.stack([A[L == k].mean(0) for k in range(K)]); var = np.stack([A[L == k].var(0) + .02 * A.var(0) + 1e-5 for k in range(K)])
            ll = lambda x: -.5 * (((x[:, None] - mu) ** 2 / var) + np.log(var)).sum(2)
            new = {i: cut(ll(X[i])) for i in tr}
            if new == bd: break
            bd = new
        res = []
        for s in (1, 2, 3):
            dt = np.array([[(b - np.flatnonzero(stages(E[i])[0] == s)[0]) * .2 for b in cut(ll(X[i]))] for i in te]); j = np.abs(dt).mean(0).argmin(); res.append(f'{np.median(dt[:, j]):+.1f} s, {np.mean(np.abs(dt[:, j]) <= .6):.0%}')
        print('+'.join(mods).ljust(26), 'K', K, '| left hold', res[0], '| right hold', res[1], '| release', res[2])
print('learned contact level per hand (2-state mixture on train):')
for h in (0, 1):
    x = np.concatenate([raw['touch'][i][:, h] for i in tr])[:, None]; g = GaussianMixture(2, random_state=0).fit(x); u = np.linspace(x.min(), x.max(), 4000)[:, None]; hi = g.means_[:, 0].argmax(); lev = np.exp(u[np.flatnonzero(g.predict_proba(u)[:, hi] > .5)[0], 0]) - .1; print('LR'[h], 'level', round(float(lev), 2), 'kcount; states', (np.exp(np.sort(g.means_[:, 0])) - .1).round(2))
    c = np.concatenate([(np.exp(raw['touch'][i][:, h]) - .1 > lev) == holds(E[i])[:, h] for i in te]); print('   same as the hand-made hold rule on held-out normal demos', round(c.mean(), 3))
