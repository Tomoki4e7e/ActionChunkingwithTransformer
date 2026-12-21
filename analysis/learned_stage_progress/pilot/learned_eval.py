"""Evaluation of learned_stages.py: do the learned stages match the contact events, does the attention switch, does anything react to a miss."""
import sys; sys.path.insert(0, '../../progress_encoder')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from evaluate import E, HERE, kind, segs, med3, rng
from segment import holds, stages
ix = np.load(Path('pred_learned') / 'index.npz'); ep, fold, st = ix['ep'], ix['fold'], ix['st']; s0 = np.searchsorted(ep, np.arange(len(E) + 1)); inn = fold[ep] >= 0
def oof(x): r = x.mean(0).astype(np.float32); r[inn] = x[fold[ep][inn], np.flatnonzero(inn)]; return r
c = pd.read_csv(HERE / 'closes.csv'); c = c[c.o - c.q >= 5]; c['first'] = ~c.duplicated(['i', 'h']); N = np.flatnonzero(kind == 'normal'); nr = np.concatenate([np.arange(s0[i], s0[i + 1]) for i in N])
SETS = {'robot firm': (c.kind == 'real') & (c.label == 'grasp') & c['first'], 'robot miss 1st': (c.kind == 'real') & (c.label == 'empty') & c['first'], 'robot miss later': (c.kind == 'real') & (c.label == 'empty') & ~c['first'], 'retry firm': (c.kind == 'retry') & (c.label == 'grasp'), 'retry miss': (c.kind == 'retry') & (c.label == 'empty'), 'normal firm': (c.kind == 'normal') & (c.label == 'grasp')}
TR = (c.kind == 'train') & (c.label == 'grasp')
def miss(name, sig, high):      # signal per close, higher = more like a miss; threshold = 99 % of the train firm closes
    v = c.apply(sig, axis=1); th = np.quantile(v[TR], .99); r = {k: f'{int((v[m] > th).sum())}/{int(m.sum())}' for k, m in SETS.items()}
    for a, b, k in (('robot miss 1st', 'robot firm', 'AUC robot'), ('retry miss', 'retry firm', 'AUC retry')): m, f = v[SETS[a]], v[SETS[b]]; r[k] = round(roc_auc_score(np.r_[np.ones(len(m)), np.zeros(len(f))], np.r_[m, f]), 2)
    return dict(signal=name, **r)
rows = []
for name in ('order4', 'predict4', 'predict6', 'label4'):
    d = np.load(Path('pred_learned') / f'{name}.npz'); K = d['z'].shape[2]; z, P = oof(d['z']), oof(d['P']); hard = d['z'].argmax(2); one = 0       # one fold's net for the stage pictures (indices of unsupervised stages differ between nets)
    print(f'\n== {name}: frames per stage, held-out normal (net 0)', np.bincount(hard[0][nr], minlength=K).tolist(), '| NMI with contact stages, 5 nets', [round(nmi(st[nr], hard[k][nr]), 2) for k in range(5)], '| NMI between nets', round(np.mean([nmi(hard[a][nr], hard[b][nr]) for a in range(5) for b in range(a)]), 2))
    print('   order over the whole demo', round(np.mean([(lambda p: (p[np.triu_indices(len(p), 5)[1]] > p[np.triu_indices(len(p), 5)[0]]).mean())(P[s0[i]:s0[i + 1]]) for i in N]), 3))
    for s, ev in ((1, 'left hold'), (2, 'right hold'), (3, 'release')):       # distance from the event to the nearest change of the learned stage, and the same for random moments (chance)
        res = []
        for k in range(5):
            dt, ch = [], []
            for i in N:
                h = hard[k][s0[i]:s0[i + 1]]; b = np.flatnonzero(np.diff(h)) + 1; q = np.flatnonzero(st[s0[i]:s0[i + 1]] == s)
                if len(q) and len(b): dt.append(np.abs(b - q[0]).min() * .2); ch += list(np.abs(np.arange(len(h))[:, None] - b).min(1) * .2)
            res.append((np.median(dt), np.mean(np.array(dt) <= .6), np.mean(np.array(ch) <= .6)))
        r = np.mean(res, 0); print(f'   {ev}: nearest learned boundary, median {r[0]:.1f} s, within 0.6 s {r[1]:.0%} (random moment {r[2]:.0%})')
    a = np.mean([[d['a'][k][nr][st[nr] == s].astype(np.float32).mean(0) for s in range(4)] for k in range(5)], 0); sd = np.std([[d['a'][k][nr][st[nr] == s].astype(np.float32).mean(0) for s in range(4)] for k in range(5)], 0)
    for s in range(4): print('   attention in contact stage', s, ' '.join(f'{m} {x:.2f}±{y:.2f}' for m, x, y in zip(('image', 'joint', 'torque', 'touch'), a[s], sd[s])))
    rows.append(miss(f'{name}: P does not rise after the close', lambda r: -(np.median(P[s0[r.i] + r.q + 3:s0[r.i] + r.q + 6]) - P[s0[r.i] + max(r.q - 1, 0)]), True))
    G = z @ np.arange(K); rows.append(miss(f'{name}: the stage does not advance after the close', lambda r: -(np.median(G[s0[r.i] + r.q + 3:s0[r.i] + r.q + 6]) - G[s0[r.i] + max(r.q - 1, 0)]), True))
    d_ = [float((np.maximum.accumulate(p) - p).max()) for i in np.flatnonzero(kind == 'real') for x, y in segs(holds(E[i]).sum(1), 2) if y - x >= 15 for p in [med3(P[s0[i] + x:s0[i] + y])]]; print('   dressing, robot: drop > 0.1 of the whole range', int((np.array(d_) > .1).sum()), '/', len(d_))
x = np.load(Path('pred_learned') / 'expect.npz'); m, s = oof(x['mean']), oof(x['sd']); g = (m - x['obs']) / s
low3 = lambda r: np.min(np.lib.stride_tricks.sliding_window_view(g[s0[r.i] + r.q + 2:s0[r.i] + min(r.o, r.q + 10), r.h], 3), 1).max() if min(r.o, r.q + 10) - r.q - 2 >= 3 else -9
rows.append(miss('expect: contact below the prediction, 0.4-2 s', low3, True)); t = pd.DataFrame(rows); t.to_csv('learned.csv', index=False); pd.set_option('display.width', 250); print('\n', t.to_string())
th = np.quantile(c[TR].apply(low3, axis=1), .99); print('\nexpect threshold', round(th, 2), 'sigma; fires while both hands hold (3 frames):')
for k in ('normal', 'real'):
    S = [(i, a, b) for i in np.flatnonzero(kind == k) for a, b in segs(holds(E[i]).sum(1), 2) if b - a >= 5]; print(k, sum(any(np.convolve(g[s0[i] + a:s0[i] + b, h] > th, np.ones(3), 'valid').max() == 3 for h in (0, 1)) for i, a, b in S), 'of', len(S))
for l, q in SETS.items(): print(l, 'expected log contact', rng([m[s0[r.i] + r.q + 4, r.h] for r in c[q].itertuples()]), 'observed', rng([x['obs'][s0[r.i] + r.q + 4, r.h] for r in c[q].itertuples()]))
