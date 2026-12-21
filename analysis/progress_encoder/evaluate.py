"""Validation of the progress estimator; see README.md. Frames are 0.2 s. All thresholds come from the out-of-fold train predictions."""
import numpy as np, pandas as pd
from pathlib import Path
from segment import HERE, ROOT, closes, holds, load, multi, stages
import sys; sys.path.insert(0, str(ROOT / 'src'))
from reach_set_eval import contact_label
z = np.load(HERE / 'pred/index.npz'); E = [load(p) for p in sorted((HERE / 'feat').glob('*.npz'))]; first = np.searchsorted(z['ep'], np.arange(len(E) + 1))
names = [p.stem for p in sorted((HERE / 'pred').glob('*.npz')) if p.stem != 'index']; PR = {n: dict(np.load(HERE / 'pred' / f'{n}.npz')) for n in names}
med3 = lambda x: np.array([np.median(x[max(0, i - 2):i + 1]) for i in range(len(x))])       # causal median of 3 frames
kind = np.array(['train' if u else 'normal' if e['src'] in ('demo_eval', 'demo_test') and not multi(e) else 'retry' if e['src'] in ('demo_eval', 'demo_test') else 'real' if e['src'] == 'real' else 'skip' for e, u in zip(E, z['used'])])
def get(n, i, which='full'): return PR[n][which][first[i]:first[i + 1]]
def prog(n, i, s, which='full'): return np.clip(med3(get(n, i, which)[:, 4 + s]), -.5, 1.5)
def segs(s, v):
    x = np.r_[False, s == v, False]; return list(zip(np.flatnonzero(x[1:] & ~x[:-1]), np.flatnonzero(~x[1:] & x[:-1])))
def rank_acc(p):
    i, j = np.triu_indices(len(p), 5); return (p[j] > p[i]).mean() if len(i) else np.nan
drawdown = lambda p: float((np.maximum.accumulate(p) - p).max())
rng = lambda x: '%.2f [%.2f-%.2f]' % tuple(np.quantile(x, [.5, .05, .95])) if len(x) else '-'
def gaps_of(i):
    x = lambda n: med3(get(n, i)[:, :4] @ np.array([0, 1, 2, 2.]))       # expected number of holding hands, one modality; released counts as 2
    return x('rank_joint') - np.minimum(x('rank_touch'), x('rank_torque'))
if __name__ == '__main__':
    # b) and e): order inside the stages, held-out normal demonstrations; dressing drawdown there and on the robot
    rows = []
    for n in names:
        for which in ('full', 'blind') if n in ('rank_all', 'frac_all') else ('full',):
            row = dict(model=n, image=which)
            for s in range(3): row[f'order_s{s}'] = np.nanmean([rank_acc(get(n, i, which)[a:b, 4 + s]) for i in np.flatnonzero(kind == 'normal') for a, b in segs(stages(E[i])[0], s)])
            for k in ('normal', 'real'):
                d = [drawdown(prog(n, i, 2, which)[a:b]) for i in np.flatnonzero(kind == k) for a, b in segs(holds(E[i]).sum(1), 2) if b - a >= 15]; row[f'dd_{k}'] = np.median(d); row[f'dd>.3_{k}'] = f'{(np.array(d) > .3).sum()}/{len(d)}'
            rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(HERE / 'ablation.csv', index=False, float_format='%.3f'); pd.set_option('display.width', 220); print(t.round(2).to_string())
    print('\nat the events, held-out normal demos: value in the last frame before | t/T')
    for s, ev in ((0, 'left grasp'), (1, 'right grasp'), (2, 'release')):
        idx = [(i, segs(stages(E[i])[0], s)[-1]) for i in np.flatnonzero(kind == 'normal')]
        print(ev, *[f"{n} {rng([prog(n, i, s)[b - 1] for i, (a, b) in idx])}" for n in ('rank_all', 'frac_all')], '| t/T', rng([b / len(E[i]['t']) for i, (a, b) in idx]), '| at half of the stage', rng([prog('rank_all', i, s)[(a + b) // 2] for i, (a, b) in idx]))
    # c) misses: closes >= 0.8 s, labelled by the raw tactile pattern (contact_label of the earlier evaluations)
    out = []
    P = np.load(ROOT / 'log/tactile_empty_pattern/both.npz'); lab = pd.read_csv(ROOT / 'analysis/multimodal_progress/closes.csv', keep_default_na=False, na_values=[''])
    rob = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=[''])
    look = {**{(r.src, r.name, r.side, int(r.close)): r.label for r in lab[lab.src != 'real'].rename(columns={'name': 'name_'}).assign(name=lambda d: d.name_).itertuples()}} if False else {}
    for r in lab.to_dict('records'):
        if r['src'] != 'real': look[('demo_' + r['src'], r['name'], r['side'], int(r['close']))] = r['label']
    for r in rob.to_dict('records'): look[('real', 'eval_' + r['run'], r['side'], int(r['close']))] = r['label']
    def label(e, h, q):
        c = [(abs(k[3] - e['t'][q]), v) for k, v in look.items() if k[:3] == (e['src'], e['name'], 'LR'[h])]; c = [x for x in c if x[0] <= 6]; return min(c)[1] if c else 'short'
    gaps = {i: gaps_of(i) for i in range(len(E))}
    for i, e in enumerate(E):
        if kind[i] == 'skip': continue
        H = holds(e); n_ = H.sum(1); p2 = prog('rank_all', i, 2); cl = closes(e)
        for h, q, o in cl:
            if o - q < 4: continue
            g = gaps[i][q:min(o, q + 15)]; never = not H[q:min(o, q + 10), h].any()
            s = min(int(H[q - 1].sum()), 2); p = prog('rank_all', i, min(s, 2)); later = [(q2, o2) for h2, q2, o2 in cl if h2 == h and q2 > q and H[q2:o2, h].any()]
            end = later[0][0] if later else min(len(p), o + 25)
            out.append(dict(i=i, kind=kind[i], run=e['name'], h=h, q=q, o=o, label=label(e, h, q), never=never, gap2=np.min(np.lib.stride_tricks.sliding_window_view(g, 3), 1).max() if len(g) >= 3 else -1, p_at=p[q], p_low=p[o:end].min() if end > o else np.nan, t_low=(p[o:end].argmin() + o - q) * .2 if end > o else np.nan, regrasp=bool(later), p_again=p[later[0][0]] if later else np.nan, up=(later[0][0] - q) * .2 if later else np.nan))
    c = pd.DataFrame(out); c.to_csv(HERE / 'closes.csv', index=False, float_format='%.3f'); print('\nlabels', c.groupby(['kind', 'label']).size().to_dict())
    # d) false rewind while dressing: the gap threshold from train (persistence 3 frames = 0.6 s)
    tr = c[(c.kind == 'train') & (c.label == 'grasp')]; TH = float(np.quantile(tr.gap2, .99)); print('gap threshold from train (99 % of firm closes)', round(TH, 2))
    for k in ('train', 'normal', 'retry', 'real'):
        for l in ('empty', 'grasp'):
            g = c[(c.kind == k) & (c.label == l)]
            if len(g): print(k, l, len(g), 'miss found by the gap', (g.gap2 > TH).sum(), '| no hold confirmed within 2 s', g.never.sum(), '| either', ((g.gap2 > TH) | g.never).sum())
    tau = np.quantile([prog('rank_all', i, 2)[segs(stages(E[i])[0], 2)[-1][1] - 1] for i in np.flatnonzero(kind == 'train')], .05); print('release threshold on the dressing progress (5 % of train)', tau.round(2))
    for k in ('normal', 'retry', 'real'):
        S = [(i, a, b) for i in np.flatnonzero(kind == k) for a, b in segs(holds(E[i]).sum(1), 2) if b - a >= 5]; nf = sum(b - a for _, a, b in S); fire = lambda x: any(np.convolve(x, np.ones(3), 'valid') == 3) if len(x) >= 3 else False
        print(k, 'both hold: segments', len(S), 'seconds', round(nf * .2), '| gap alone fires', sum(fire(gaps[i][a:b] > TH) for i, a, b in S), 'segments,', round(100 * sum((gaps[i][a:b] > TH).sum() for i, a, b in S) / nf, 1), '% of frames')
        L = [(i, a, b) for i, a, b in S if b < len(E[i]['t'])]; rel = [prog('rank_all', i, 2)[max(a, b - 5):b].max() >= tau for i, a, b in L]; last = [segs(holds(E[i]).sum(1), 2)[-1] == (a, b) for i, a, b in L]
        print('   end of the double hold taken as finished', sum(r for r, l in zip(rel, last) if l), 'of', sum(last), '(last one) ;', sum(r for r, l in zip(rel, last) if not l), 'of', len(last) - sum(last), '(earlier ones = loss)')
    m = c[(c.label == 'empty') & c.kind.isin(['retry', 'real'])]
    print('\nafter a miss: stage stayed', m.groupby('kind').never.agg(['sum', 'size']).to_dict('index'))
    for (k, r), g in m.groupby(['kind', 'regrasp']): print(k, 'regrasp later' if r else 'no regrasp', len(g), 'p at the miss', rng(g.p_at), 'lowest after opening', rng(g.p_low.dropna()), 'drop >= .1:', int((g.p_at - g.p_low >= .1).sum()), 'median s to the low', g.t_low.median(), '| p at the next firm close', rng(g.p_again.dropna()), 'after s', g.up.median())
