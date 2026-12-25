"""Arm-motion metrics beside the demo arm error (README "Arm-motion metrics beside the arm error", written before any result).
  python arm_motion.py label=ckpt [label=ckpt ...]     (label off16k / m4 / m13 / m12b / m14 ...)
Per model: out/arm_motion_<label>_demos.csv (per frame and arm), out/arm_motion_<label>_real.csv (firm real grasps); summary appended to out/arm_motion.txt."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_act  # noqa: F401  (installs the ⑬ / ⑫b loaders)
from eval_act import G
E = G.E
D2 = np.rad2deg(1.)
ARMS = (slice(0, 7), slice(9, 16))
KS = [6, 10, 15, 20, 30, 45, 60]


def rms(v, axis=-1):
    return np.sqrt((v ** 2).mean(axis))


def demo_rows(p, label):
    rows = []
    for e, f, h in E.demo_set(p):
        S = e['S'].astype(np.float64); ts = np.arange(0, len(S) - 15, 5)
        c = p(S[ts].astype(np.float32), [e['img'](int(t)) for t in ts], None if p.enc is None else p.enc(f)[0][ts]).astype(np.float64)
        n = h[ts].sum(1); ever = np.maximum.accumulate(h.any(1))
        for j, t in enumerate(ts):
            m = min(30, len(S) - 1 - t)
            stage = ('after' if ever[t] else 'pre') if n[j] == 0 else ('one' if n[j] == 1 else 'two')
            for a, s in enumerate(ARMS):
                P = (c[j, :m, s] - S[t, s]) * D2; R = (S[t + 1:t + 1 + m, s] - S[t, s]) * D2; e_ = P - R
                nr = np.linalg.norm(R, axis=1); u = np.where(nr[:, None] >= .5 * np.sqrt(7), R / np.maximum(nr, 1e-9)[:, None], 0.)
                al = (e_ * u).sum(1); off = np.linalg.norm(e_ - al[:, None] * u, axis=1)
                k20 = min(19, m - 1)
                rows.append(dict(model=label, ep=e['name'], t=t, stage=stage, arm='LR'[a], holding=bool(h[t, a]),
                                 err=np.abs(e_).mean(), hold_err=np.abs(R).mean(),
                                 sumP=np.linalg.norm(P, axis=1).sum(), sumR=nr.sum(),
                                 rec_end=rms(R[-1]), cos=float((P * R).sum() / max(np.linalg.norm(P) * np.linalg.norm(R), 1e-9)),
                                 along_abs=np.abs(al).mean() / np.sqrt(7), along=al.mean() / np.sqrt(7), off=off.mean() / np.sqrt(7),
                                 plan20=rms(P[k20]), rec20=rms(R[k20])))
    return pd.DataFrame(rows)


def real_rows(p, label):
    cl = pd.read_csv(ROOT / 'analysis/real_m4_m13_1223/out/closes.csv')
    cl = cl[(cl.n == 1) & (cl.label == 'grasp')].reset_index(drop=True)
    eps, X, imgs, meta = {}, [], [], []
    for i, r in cl.iterrows():
        if r.run not in eps: eps[r.run] = next(G.real_episodes(str(ROOT / 'output/online' / f'eval_{r.run}')))
        e = eps[r.run]; lim = r.held if r.open > 0 else r['T'] - r.close - 1
        for k in KS:
            if k < lim and r.close + k < r['T'] - 1:
                t = r.close + k; X.append(e['S'][t].astype(np.float32)); imgs.append(e['img'](int(t))); meta.append((i, k))
    ch = p(np.stack(X), imgs, None)
    rows = []
    for (i, k), c, x in zip(meta, ch, X):
        r = cl.loc[i]; s = G.ARM[r.side]
        rows.append(dict(model=label, run=r.run, side=r.side, src_model=r.model, k=k, plan20=rms((c[19, s] - x[s]) * D2)))
    return pd.DataFrame(rows)


def summarize(d, r):
    out = []
    for (m, st), g in d.groupby(['model', 'stage'], sort=False):
        mv = g[g.rec_end >= 1]
        out.append(dict(model=m, stage=st, frames=len(g) // 2, arm_err=g.err.mean(), hold_still=g.hold_err.mean(),
                        ratio_pooled=g.sumP.sum() / g.sumR.sum(), ratio_med=(mv.sumP / mv.sumR).median(), cos_med=mv.cos.median(),
                        moving=len(mv), along_abs=g.along_abs.mean(), along=g.along.mean(), off=g.off.mean()))
    t = pd.DataFrame(out).set_index(['model', 'stage'])
    hold = d[d.holding]
    st = hold.groupby('model', sort=False).apply(lambda g: pd.Series(dict(holding_frames=len(g), demo_moves=int((g.rec20 >= 2).sum()),
                                                                     wrong_stops=int(((g.plan20 < 1) & (g.rec20 >= 2)).sum()),
                                                                     wrong_stop_rate=((g.plan20 < 1) & (g.rec20 >= 2)).sum() / max((g.rec20 >= 2).sum(), 1),
                                                                     demo_stop_rate=(g.rec20 < 1).mean())))
    rr = r.groupby('model', sort=False).apply(lambda g: pd.Series(dict(frames=len(g), closes=g.groupby(['run', 'side']).ngroups,
                                                                  stop_rate=(g.plan20 < 1).mean(), plan20_med=g.plan20.median())))
    rk = r.assign(stop=r.plan20 < 1).pivot_table(index='model', columns='k', values='stop', aggfunc='mean', sort=False)
    return t, st, rr, rk


if __name__ == '__main__':
    import torch
    torch.set_num_threads(3)
    D, Rr = [], []
    for a in sys.argv[1:]:
        label, ck = a.split('=', 1); t0 = time.time(); p = E.Policy(Path(ck).resolve())
        d = demo_rows(p, label); r = real_rows(p, label)
        d.to_csv(HERE / f'out/arm_motion_{label}_demos.csv', index=False, float_format='%.4g'); r.to_csv(HERE / f'out/arm_motion_{label}_real.csv', index=False, float_format='%.4g')
        D.append(d); Rr.append(r); print(label, round(time.time() - t0), 's', flush=True)
        del p; torch.cuda.empty_cache()
    t, st, rr, rk = summarize(pd.concat(D), pd.concat(Rr))
    pd.set_option('display.width', 250)
    txt = (f'== arm motion on 40 unseen demos ({time.strftime("%m-%d %H:%M")}); deg; frames = frames per arm; ratio = planned/recorded path length; '
           'cos over moving frames (recorded ≥ 1 deg at the horizon); along < 0 = behind the recorded path\n' + t.round(3).to_string() +
           '\n-- holding arm, demos: wrong stop = planned 20-step change < 1 deg while recorded ≥ 2 deg (rate over demo_moves); demo_stop_rate = recorded < 1 deg\n'
           + st.round(3).to_string() + '\n-- 58 firm real grasps (12-23), k = 6..60: planned 20-step change of that arm < 1 deg\n' + rr.round(3).to_string()
           + '\n-- stop rate by k\n' + rk.round(2).to_string())
    print(txt); open(HERE / 'out/arm_motion.txt', 'a').write(txt + '\n')
