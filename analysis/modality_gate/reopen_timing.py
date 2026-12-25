"""Reopening delay and arm motion before reopening (README "Added measures"). Evaluation only.
  python reopen_timing.py summary          rollout / selfclose CSVs of agg_compare.py mode T (rule ref) -> printed + out/reopen_timing.txt
  python reopen_timing.py openloop         today's real first closes (analysis/real_m4_m13_1223/out/closes.csv), recorded inputs, ④ and ⑬:
                                           plan at k steps after the close; touch swap miss <-> firm -> out/reopen_openloop.csv"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
MODELS = {'④': ('m4', ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'),
          '⑬': ('m13', ROOT / 'log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt')}
KS = [0, 3, 6, 10, 15, 20, 30, 45, 60]


def summary():
    out = []
    for kind in ('rollout', 'selfclose'):
        rows = []
        for mdl, (tag, _) in MODELS.items():
            f = HERE / f'out/agg_{tag}_T_{kind}.csv'
            if not f.is_file(): continue
            d = pd.read_csv(f)
            for mode, g in d.groupby('mode'):
                o = g.open[g.open >= 0]
                rows.append(dict(model=mdl, mode=mode, n=len(g), opened=len(o), open_med=o.median(), open_p90=o.quantile(.9),
                                 within5=(o <= 5).sum(), within10=(o <= 10).sum(), within20=(o <= 20).sum(),
                                 travel_open_med=g.travel_open.median() if 'travel_open' in g else np.nan, px_open_med=g.px_open.median() if 'px_open' in g else np.nan,
                                 travel_10=g.travel_10.median(), travel_30=g.travel_30.median(), px_10=g.px_10.median(), px_30=g.px_30.median()))
        out.append(f'== {kind} (rule ref = robot r2 setting; open = steps after the close; travel = rms joint change of that arm from the close, deg; px = hand displacement in the image)')
        out.append(pd.DataFrame(rows).round(1).to_string(index=False))
    out.append('robot (analysis/real_m4_m13_1223/out/reopen.csv, first misses, r2): ④ opens after 10–13 steps, arm travel 1.0–2.3°; ⑬ 25–123 steps, travel 4.6–15°')
    txt = '\n'.join(out); print(txt); (HERE / 'out/reopen_timing.txt').write_text(txt + '\n')


def openloop(models=None):
    import eval_act  # noqa: F401
    from eval_act import G
    E, R = G.E, G.R
    cl = pd.read_csv(ROOT / 'analysis/real_m4_m13_1223/out/closes.csv')
    cl = cl[(cl.n == 1) & cl.label.isin(['empty', 'grasp'])].reset_index(drop=True)
    eps = {}
    def ep(run):
        if run not in eps: eps[run] = next(G.real_episodes(str(ROOT / 'output/online' / f'eval_{run}')))
        return eps[run]
    frames = []          # (row index, k)
    for i, r in cl.iterrows():
        lim = r.held if r.open > 0 else r['T'] - r.close - 1
        frames += [(i, k) for k in KS if k < lim and r.close + k < r['T'] - 1]
    donors = {(side, lab): [i for i, r in cl.iterrows() if r.side == side and r.label == lab] for side in 'LR' for lab in ('empty', 'grasp')}
    rows = []; models = models or MODELS
    for mdl, (tag, ck) in models.items():
        p = E.Policy(ck); start = time.time(); net = p.model.model; ws = []
        if hasattr(net, '_mw'):       # ⑫b: learned arm weights of every forward, (B, 5 branches, 2 arms)
            net.register_forward_hook(lambda m, i, o: ws.append(m._mw['w'].detach().cpu().numpy()))
        for variant in ('recorded', 'swapped'):
            X, imgs, meta = [], [], []
            for i, k in frames:
                r = cl.loc[i]; e = ep(r.run); S = e['S'].astype(np.float64); t = r.close + k; x = S[t].copy(); tac = R.TAC[r.side]
                if variant == 'swapped':
                    other = 'grasp' if r.label == 'empty' else 'empty'
                    cand = [j for j in donors[(r.side, other)] if cl.loc[j].close + k < cl.loc[j]['T'] - 1 and (cl.loc[j].open <= 0 or k < cl.loc[j].held)][:3]
                    if not cand: continue
                    for j in cand:
                        d = cl.loc[j]; Sd = ep(d.run)['S']; xx = x.copy(); xx[tac] = Sd[d.close + k, tac]
                        X.append(xx); imgs.append(e['img'](int(t))); meta.append((i, k, j))
                    continue
                X.append(x); imgs.append(e['img'](int(t))); meta.append((i, k, -1))
            ws.clear(); ch = p(np.stack(X).astype(np.float32), imgs, None); W_ = np.concatenate(ws) if ws else None
            for n_, ((i, k, j), c, x) in enumerate(zip(meta, ch, X)):
                r = cl.loc[i]; s = G.ARM[r.side]; w = R.WIDTH[r.side]
                d20 = c[20, s] - x[s]; px = E.pixel(r.side, c[20, s]) - E.pixel(r.side, x[s])
                rows.append(dict(model=mdl, variant=variant, run=r.run, side=r.side, label=r.label, src_model=r.model, k=k, donor=j,
                                 head_w=c[0, w] * 1e3, head_open=c[0, w] > .035, any_open15=(c[:15, w] > .035).any(),
                                 arm20_deg=float(np.rad2deg(np.sqrt((d20 ** 2).mean()))), dx20=float(px[0]), dy20=float(px[1]),
                                 **({f'w_{b}': float(W_[n_, bi, 0 if r.side == 'L' else 1]) for bi, b in enumerate(['image', 'joints', 'torque', 'ltouch', 'rtouch'])} if W_ is not None else {})))
        print(mdl, round(time.time() - start), 's', flush=True)
    d = pd.DataFrame(rows); tag = '_'.join(v[0] for v in models.values()); d.to_csv(HERE / f'out/reopen_openloop_{tag}.csv', index=False, float_format='%.4g')
    a = d.groupby(['model', 'variant', 'label', 'k']).agg(n=('k', 'size'), head_open=('head_open', 'mean'), open15=('any_open15', 'mean'),
                                                          arm20_deg=('arm20_deg', 'median'), dy20=('dy20', 'median'), dx20=('dx20', 'median')).round(2)
    txt = ('open loop on today\'s real first closes (recorded inputs). head_open = share of plans whose first width > 35 mm; open15 = opens within '
           'the first 15 chunk steps; arm20 = planned arm change over 20 steps (rms deg); dy20/dx20 = planned hand motion in the image over 20 steps '
           '(px, image y grows downwards). swapped = touch of that hand replaced by the touch of a firm grasp (for misses) or a miss (for grasps) of the '
           'same hand at the same k (up to 3 donors)\n' + a.to_string())
    if 'w_image' in d:
        txt += '\nlearned arm weights of that hand\'s arm (⑫b), median: \n' + d[d.model.isin([m for m in models if 'w_image' in d])].groupby(['model', 'variant', 'label'])[[c for c in d if c.startswith('w_')]].median().round(3).to_string()
    print(txt); open(HERE / 'out/reopen_timing.txt', 'a').write('\n' + txt + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'openloop' and len(sys.argv) > 2:      # label=ckpt ...
        openloop({a.split('=', 1)[0]: (a.split('=', 1)[0], Path(a.split('=', 1)[1]).resolve()) for a in sys.argv[2:]})
    else:
        {'summary': summary, 'openloop': openloop}[sys.argv[1]]()
