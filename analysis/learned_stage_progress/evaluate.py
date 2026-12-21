"""Validation; contact events and tactile labels are used here only. Thresholds: 99 % quantile over the firm closes of the train demos (out of fold)."""
import numpy as np, pandas as pd, sys
from segment_free import HERE, MOD
import importlib.util; sp = importlib.util.spec_from_file_location('ev', HERE.parent / 'progress_encoder/evaluate.py'); ev = importlib.util.module_from_spec(sp); sp.loader.exec_module(ev)
from segment import holds, stages
E, kind, segs, med3 = ev.E, ev.kind, ev.segs, ev.med3; n = np.array([len(e['t']) for e in E]); s0 = np.r_[0, np.cumsum(n)]; N = np.flatnonzero(kind == 'normal'); st = np.concatenate([stages(e)[0] for e in E]); nr = np.concatenate([np.arange(s0[i], s0[i + 1]) for i in N]); H = {i: holds(E[i]) for i in range(len(E))}
c = pd.read_csv(HERE.parent / 'progress_encoder/closes.csv'); c['first'] = ~c.duplicated(['i', 'h']); R = list(c.itertuples()); TR = ((c.kind == 'train') & (c.label == 'grasp')).values
SETS = {'robot miss 1st': (c.kind == 'real') & (c.label == 'empty') & c['first'], 'robot miss later': (c.kind == 'real') & (c.label == 'empty') & ~c['first'], 'retry miss': (c.kind == 'retry') & (c.label == 'empty'), 'false: train': TR, 'false: normal': (c.kind == 'normal') & (c.label == 'grasp'), 'false: retry': (c.kind == 'retry') & (c.label == 'grasp'), 'false: robot 1st': (c.kind == 'real') & (c.label == 'grasp') & c['first']}
win = lambda x, r, a=0, b=10: (lambda y: np.min(np.lib.stride_tricks.sliding_window_view(y, 3), 1).max() if len(y) >= 3 else -99)(x[s0[r.i] + r.q + a:s0[r.i] + min(r.o, r.q + b)])
out = []; S2 = {k: [(i, a, b) for i in np.flatnonzero(kind == k) for a, b in segs(H[i].sum(1), 2) if b - a >= 15] for k in ('normal', 'real')}
def add(name, v, series=None):
    v = np.asarray(v, float); th = np.quantile(v[TR], .99); r = dict(signal=name, **{k: f'{int((v[m.values if hasattr(m, "values") else m] > th).sum())}/{int(np.sum(m))}' for k, m in SETS.items()})
    if series is not None:
        for k, S in S2.items(): r[f'fires in dressing, {k}'] = f"{sum(np.min(np.lib.stride_tricks.sliding_window_view(series[s0[i] + a:s0[i] + b], 3), 1).max() > th for i, a, b in S)}/{len(S)}"
    out.append(r)
rule = np.array([not H[r.i][r.q:min(r.o, r.q + 4), r.h].any() for r in R]).astype(float); out.append(dict(signal='rule: 0.6 s closed, no contact', **{k: f'{int(rule[np.asarray(m)].sum())}/{int(np.sum(m))}' for k, m in SETS.items()}))
x = np.load(HERE / 'pilot/pred_learned/expect.npz'); ix = np.load(HERE / 'pilot/pred_learned/index.npz'); inn = ix['fold'][ix['ep']] >= 0
def oof(v): r = v.mean(0); r[inn] = v[ix['fold'][ix['ep']][inn], np.flatnonzero(inn)]; return r
sur = (oof(x['mean']) - x['obs']) / oof(x['sd']); add('expectation: touch below the prediction from image + joint', [win(sur[:, r.h], r, 2) for r in R], sur.max(1))
for v in ('free', 'contact7', 'weak'):
    d = np.load(HERE / f'out/{v}.npz'); K = d['z_full_0'].shape[1]; print(f'\n=== {v} K={K}')
    for kd in ('full', 'blind'):
        for seed in (0, 1):
            P, z, a = [d[f'{q}_{kd}_{seed}'].astype(np.float32) for q in 'Pza']; h = z.argmax(1); q = [P[s0[i]:s0[i + 1], 0] for i in N]; order = np.mean([(p[np.triu_indices(len(p), 5)[1]] > p[np.triu_indices(len(p), 5)[0]]).mean() for p in q]); dd = {k: [float((np.maximum.accumulate(p) - p).max()) for i, a_, b in S for p in [med3(P[s0[i] + a_:s0[i] + b, 0])]] for k, S in S2.items()}
            t = []
            for s in (1, 2, 3):
                w = [(b := np.flatnonzero(np.diff(h[s0[i]:s0[i + 1]])) + 1, int(np.flatnonzero(stages(E[i])[0] == s)[0])) for i in N]; w = [min([abs(b - e).min() if len(b) else 99]) * .2 for b, e in w]; t.append(f'{np.median(w):.1f}s {np.mean(np.array(w) <= .6):.0%}')
            print(kd, 'seed', seed, '| stage = offline cut', f"{(h[nr] == d['y'][nr]).mean():.2f}", '| order', f'{order:.3f}', '| to the events L/R/release', *t, '| dressing drop > .1 of the range:', {k: f'{int((np.array(o) > .1).sum())}/{len(o)}' for k, o in dd.items()})
    y = d['y']; al = [np.stack([d[f'a_full_{s}'].astype(np.float32)[nr][y[nr] == k].mean(0) for k in range(K)]) for s in (0, 1)]
    print('attention per learned stage (' + '/'.join(MOD) + '), seed 0 | seed 1 | share of frames with 0/1/2/after holding hands')
    for k in range(K): print('  ', k, al[0][k].round(2), al[1][k].round(2), np.bincount(st[nr][y[nr] == k], minlength=4) / max((y[nr] == k).sum(), 1).round(2) if False else (np.bincount(st[nr][y[nr] == k], minlength=4) / max((y[nr] == k).sum(), 1)).round(2))
    for kd in ('full', 'blind'):
        P = np.mean([d[f'P_{kd}_{s}'].astype(np.float32) for s in (0, 1)], 0); P = np.stack([np.concatenate([med3(P[s0[i]:s0[i + 1], j]) for i in range(len(E))]) for j in range(5)], 1)
        g = P[:, 2] - np.minimum(P[:, 3], P[:, 4]); add(f'{v} {kd}: joint ahead of torque / touch', [win(g, r) for r in R], g)
        if kd == 'full':
            w = P[:, 1:].max(1) - P[:, 1:].min(1); add(f'{v}: largest spread of any two modalities', [win(w, r) for r in R], w)
            add(f'{v}: fused progress does not rise', [-(np.median(P[s0[r.i] + r.q + 3:s0[r.i] + r.q + 6, 0]) - P[s0[r.i] + max(r.q - 3, 0), 0]) if r.o - r.q >= 5 else -9 for r in R])
t = pd.DataFrame(out); t.to_csv(HERE / 'out/miss.csv', index=False); pd.set_option('display.width', 300, 'display.max_colwidth', 70); print('\n', t.to_string())
