"""README 2: the miss detector (width -> expected contact - measured) on the labelled closes of the robot runs, evaluation only -> out/detect.txt
Labels: analysis/real_1224/regrasp/attempts.csv (empty / none = miss, grasp = grasp). They are made from the touch as well, so this checks timing and
transfer to other days, not an independent truth. Unseen demos: first closes that hold."""
from replay import *
from reach_data import demos
from rereach import HandState
from multiprocessing import Pool
M = contact()


def events(S, side):
    x, out = M.touch(S), []; w = S[:, SIDES[side]['width']]; op = np.flatnonzero(w > .035)[:20]
    if len(op) < 20: return None
    short = M.shortage(x, x[op][:, SIDES[side]['touch']].mean(0), side); h = HandState(M.miss_above[side], M.grasp_below[side])
    for t in range(op[-1] + 1, len(S)):
        e = h.observe(t, w[t], short[t])
        if e: out.append((t, e))
    return out, short


def one(a):
    run, g = a; rows = []; d = pd.read_csv(ON / run / 'inference.csv', usecols=COLS)[COLS].to_numpy()
    for side in SIDES:
        r = events(d, side)
        for c in g[g.side == side[0].upper()].itertuples():
            if r is None: continue
            e = [t for t, k in r[0] if k == 'miss' and c.close <= t < c.open]; v = r[1][c.close + 3:min(c.close + 10, c.open)]
            rows.append(dict(run=run, src=c.src, side=side, n=c.n, label=c.label, miss=bool(e), delay=e[0] - c.close if e else np.nan, shortage=np.nanmean(v) if len(v) else np.nan, before=np.nanmean(r[1][max(0, c.close - 10):c.close])))
    return rows


if __name__ == '__main__':
    at = pd.read_csv(R / 'analysis/real_1224/regrasp/attempts.csv'); at = at[at.src.isin(['1224', 'old'])]; at = at[[(ON / r / 'inference.csv').is_file() for r in at.run]]
    with Pool(5) as p: D = pd.DataFrame(sum(p.map(one, list(at.groupby('run')), chunksize=4), []))
    D.to_csv(ME / 'out/detect.csv', index=False, float_format='%.4g'); out = []; say = lambda s: (print(s), out.append(s))
    auc = lambda p, n: (np.asarray(p)[:, None] > np.asarray(n)[None]).mean() if len(p) and len(n) else np.nan
    for src in ('1224', 'old'):
        for side in SIDES:
            for nm, g in (('first closes', D[(D.src == src) & (D.side == side) & (D.n == 1)]), ('later closes', D[(D.src == src) & (D.side == side) & (D.n > 1)])):
                m, h = g[g.label.isin(['empty', 'none'])], g[g.label == 'grasp']
                say(f'{src} {side} {nm}: misses found {m.miss.sum()}/{len(m)} (delay after the close, steps: median {m.delay.median():.0f}, 90 % {m.delay.quantile(.9):.0f}); grasps called a miss {h.miss.sum()}/{len(h)}; AUC miss v grasp {auc(m.shortage.dropna(), h.shortage.dropna()):.2f}, miss v 10 steps before a close {auc(m.shortage.dropna(), g.before.dropna()):.2f}')
    d = [x for x in demos()[0] if x['set'] == 'test']
    for side in SIDES: say(f"unseen demos {side}: first closes that hold called a miss {sum(any(k == 'miss' and x['first'][side] <= t < x['reopen'][side] for t, k in events(x['states'], side)[0]) for x in d)}/{len(d)}")
    (ME / 'out/detect.txt').write_text('\n'.join(out) + '\n')
