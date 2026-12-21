"""Unsupervised stages: every train demo (95, one close per hand) is cut into K consecutive stages shared by all demos; no contact label.
 level  within a stage the observation is Gaussian around the stage mean        dyn  a stage-specific linear model predicts the next observation (0.2 s)
Variance per stage and channel = learned weight of each modality in the stage. Hard EM (exact cut by dynamic programming), each seed = another random start AND a bootstrap of the demos.
Selection uses no contact event: seed stability of the boundaries on held-out demos. Contact events only score the result."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'progress_encoder'))
from segment import load, multi, stages
HERE = Path(__file__).resolve().parent; FEAT = HERE.parent / 'progress_encoder/feat'; MOD = ('image', 'joint', 'torque', 'touch')
def data():
    E = [load(p) for p in sorted(FEAT.glob('*.npz'))]; tr = np.array([e['src'] == 'demo_train' and not multi(e) for e in E]); te = np.array([e['src'] in ('demo_eval', 'demo_test') and not multi(e) for e in E])
    F = {}
    for m in MOD:
        x = [np.stack([np.log(.1 + np.linalg.norm(e['touch'][:, c], axis=1)) for c in (slice(0, 90), slice(90, 180))], 1) if m == 'touch' else e[m] for e in E]; A = np.concatenate([x[i] for i in np.flatnonzero(tr)]); mu, sd = A.mean(0), A.std(0) + 1e-3
        V = np.linalg.svd(((A - mu) / sd)[::4], full_matrices=False)[2][:6]; w = np.sqrt((((A - mu) / sd @ V.T) ** 2).mean(0).sum()); F[m] = [((y - mu) / sd) @ V.T / w for y in x]
    return E, tr, te, F
def cut(ll):
    T, K = ll.shape; cs = np.vstack([np.zeros(K), np.cumsum(ll, 0)]); b = cs[:, 0].copy(); b[0] = -np.inf; args = []
    for k in range(1, K):
        v = b - cs[:, k]; v = np.r_[-np.inf, v[:-1]]; m = np.maximum.accumulate(v); new = np.r_[True, v[1:] > m[:-1]]; args.append(np.maximum.accumulate(np.where(new, np.arange(T + 1) - 1, 0))); b = m + cs[:, k]
    out, t = [], T
    for a in args[::-1]: t = int(a[t]); out.append(t)
    return out[::-1]
class Model:
    def __init__(s, K, kind): s.K, s.kind = K, kind
    def design(s, x): return np.c_[np.vstack([x[:1], x[:-1]]), np.ones(len(x))] if s.kind == 'dyn' else np.ones((len(x), 1))
    def fit(s, X, seed, it=30):
        r = np.random.default_rng(seed); pick = r.choice(len(X), len(X)); X = [X[i] for i in pick]; D = [s.design(x) for x in X]; A, DD = np.concatenate(X), np.concatenate(D); base = .02 * A.var(0) + 1e-6
        bd = [np.sort(r.choice(np.arange(4, len(x) - 4), s.K - 1, replace=False)).tolist() if seed else np.linspace(0, len(x), s.K + 1).astype(int)[1:-1].tolist() for x in X]
        for _ in range(it):
            L = np.concatenate([np.searchsorted(b, np.arange(len(x)), side='right') for b, x in zip(bd, X)]); s.W, s.v = [], []
            for k in range(s.K):
                d, y = DD[L == k], A[L == k]
                if len(y) < 30: d, y = DD, A
                w = np.linalg.solve(d.T @ d + 1e-2 * np.eye(d.shape[1]), d.T @ y); s.W.append(w); s.v.append(((y - d @ w) ** 2).mean(0) + (base if s.kind == 'level' else base * .1))
            new = [cut(s.ll(x)) for x in X]
            if new == bd: break
            bd = new
        return s
    def ll(s, x): d = s.design(x); return np.stack([-.5 * ((x - d @ w) ** 2 / v + np.log(v)).sum(1) for w, v in zip(s.W, s.v)], 1)
def match(b, ev, tol=3):      # share of the contact events with a boundary within 0.6 s
    return [min(abs(x - e) for x in b) <= tol for e in ev]
if __name__ == '__main__':
    t0 = time.time(); E, tr, te, F = data(); I, J = np.flatnonzero(tr), np.flatnonzero(te); ev = {i: [int(np.flatnonzero(stages(E[i])[0] == s)[0]) for s in (1, 2, 3)] for i in J}; rows = []
    for mods in (MOD, ('image', 'joint'), ('torque', 'touch'), ('joint', 'torque', 'touch')):
        X = [np.concatenate([F[m][i] for m in mods], 1) for i in range(len(E))]
        for kind in ('level', 'dyn'):
            for K in range(3, 9):
                B = np.array([[cut(M.ll(X[i])) for i in J] for M in [Model(K, kind).fit([X[i] for i in I], s) for s in range(3)]]); st = np.mean([np.median(np.abs(B[a] - B[b])) * .2 for a in range(3) for b in range(a)]); w6 = np.mean([np.mean(np.abs(B[a] - B[b]) <= 3) for a in range(3) for b in range(a)])
                hit = np.mean([[match(B[s, j], ev[i]) for j, i in enumerate(J)] for s in range(3)], (0, 1)); prec = np.mean([[any(abs(x - e) <= 3 for e in ev[i]) for x in B[s, j]] for s in range(3) for j, i in enumerate(J)]); chance = np.mean([np.mean([min(abs(x - t) for x in B[0, j]) <= 3 for t in range(len(X[i]))]) for j, i in enumerate(J)])
                rows.append(dict(mods='+'.join(mods), kind=kind, K=K, same_across_seeds=w6, left=hit[0], right=hit[1], release=hit[2], recall=hit.mean(), precision=prec, chance=chance))
        print(mods, round(time.time() - t0), 's', flush=True)
    d = pd.DataFrame(rows); d.to_csv(HERE / 'out/segmentation.csv', index=False, float_format='%.3f'); print(d.round(2).to_string())
