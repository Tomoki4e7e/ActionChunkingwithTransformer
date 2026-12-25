"""Upper-bound experiment: ⑨ (train + A) and ⑩ (train + B) against ④ on the same held-out scenes.
  1 held-out regrasp scenes (diagnostic 3), pooled over both folds, per-episode paired differences with 95 % bootstrap intervals
  2 real empty closes (torque-corrected rollout): opens, backs off, gets closer to the opening; paired against ④
  3 wrong openings after a firm grasp and back-off discrimination (synthetic miss vs the same scene with the grasp)
  4 arm error on the held-out demos that are not regrasp demos, right-arm following on robot recordings"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; PA, RD = ROOT / 'analysis/progress_act/out', ROOT / 'analysis/reaim_diagnosis/out'
F = json.load(open(Path(__file__).with_name('folds.json'))); A, B = ({n for _, n in F[g]} for g in 'AB')
REF, FOLDS = 'm4_nogeom_noattn', {'m9_regrasp_trainA': B, 'm10_regrasp_trainB': A}       # model -> its held-out regrasp episodes
rng = np.random.default_rng(0)
ci = lambda x: '%+.2f [%+.2f, %+.2f] (n=%d)' % (np.mean(x), *np.percentile([rng.choice(x, len(x)).mean() for _ in range(4000)], [2.5, 97.5]), len(x))

print('== 1 held-out regrasp scenes: open after an empty close (diagnostic 3)')
ref = pd.read_csv(RD / f'{REF}_regrasp.csv'); rows = []
for m, held in FOLDS.items():
    d = pd.read_csv(RD / f'{m}_regrasp.csv')
    for kind in ('open after empty close', 'reach before first close'):
        for who, q in (('fold', d), ('m4', ref)):
            g = q[(q.kind == kind) & q.ep.isin(held)]; mv = g[g.actual_deg > .5]
            per = mv.groupby('ep').agg(cos=('cos', 'mean'), gain=('gain', 'median'), px_cos=('px_cos', 'mean')).join(g.groupby('ep').err_deg.mean())
            rows += [dict(model=m, kind=kind, who=who, ep=e, **r) for e, r in per.iterrows()]
    tr = d[(d.kind == 'open after empty close') & d.ep.isin(A | B) & ~d.ep.isin(held)]
    print(f'  {m}: its own TRAINING regrasp episodes, cos {tr[tr.actual_deg > .5].cos.mean():.2f} (sanity: should be high)')
t = pd.DataFrame(rows)
for kind, g in t.groupby('kind', sort=False):
    w = g.pivot_table(index=['model', 'ep'], columns='who', values=['cos', 'gain', 'px_cos', 'err_deg'])
    print(f'  {kind}: {len(w)} held-out episodes')
    for v in ('cos', 'px_cos', 'gain', 'err_deg'):
        x = w[v].dropna(); print(f'    {v:8s} m4 {x.m4.mean():.2f} -> folds {x.fold.mean():.2f}   paired difference {ci((x.fold - x.m4).to_numpy())}')
t.to_csv(Path(__file__).with_name('held_out_regrasp.csv'), index=False, float_format='%.4g')

print('== 2/3 torque-corrected rollout')
def roll(n): d = pd.read_csv(PA / f'{n}_rectorque_rollout.csv'); return d[d.config.isin(['plain', 'tokens'])].assign(op=lambda x: x.open >= 0, b=lambda x: x.back >= .3, near=lambda x: x.err1 < x.err0 - 2)
r0 = roll(REF)
for m in FOLDS:
    r1 = roll(m); x = r0.merge(r1, on=['run', 'side', 'mode'], suffixes=('_4', '_n'))
    real = x[x['mode'] == 'real']; s = []
    for what, a, b in (('opens', real.op_4, real.op_n), ('backs off', real.b_4, real.b_n), ('backs off and gets closer', real.b_4 & real.near_4, real.b_n & real.near_n)):
        s.append(f'{what} {a.sum()}->{b.sum()} (+{(b & ~a).sum()}/-{(a & ~b).sum()})')
    print(f'  {m} real empty closes (25): ' + '; '.join(s) + f'; median error at the re-close {real.err1_4.median():.1f} -> {real.err1_n.median():.1f} px (at the miss {real.err0_4.median():.1f})')
    p = {k: x[x['mode'] == k] for k in ('miss', 'ctrl')}
    for tag, sfx in (('m4', '_4'), (m, '_n')):
        print(f'    {tag:20s} firm grasp: opens {p["ctrl"]["op" + sfx].sum()}/45, backs off {p["ctrl"]["b" + sfx].sum()}/45; synthetic miss: opens {p["miss"]["op" + sfx].sum()}/45, backs off {p["miss"]["b" + sfx].sum()}/45; discrimination {p["miss"]["b" + sfx].mean() - p["ctrl"]["b" + sfx].mean():.2f}')

print('== 4 arm error on held-out demos that are not regrasp demos (deg per demo, paired) and right-arm following')
a = pd.read_csv(PA / f'{REF}_demos.csv')
for m in FOLDS:
    b = pd.read_csv(PA / f'{m}_demos.csv'); keep = lambda q: q[~q.ep.isin(A | B)].groupby(['ep', 'hands']).arm_deg.mean()
    d = (keep(b) - keep(a)).unstack()
    print(f'  {m}: ' + ', '.join(f'{h} hands {ci(d[h].dropna().values)}' for h in (0, 1, 2)))
    ra, rb = (pd.read_csv(PA / f'{k}_reach.csv') for k in (REF, m)); mm = ra.merge(rb, on=['src', 'name', 'pos'])
    for src, g in mm.groupby('src'):
        gain = lambda q, c: np.polyfit(q.pos, q[c], 1)[0] / .1; bo = [gain(q, 'score_y') - gain(q, 'score_x') for q in (g.iloc[rng.integers(0, len(g), len(g))] for _ in range(2000)) if q.pos.nunique() > 1]
        print(f"    {src} right-arm following {gain(g, 'score_x'):.2f} -> {gain(g, 'score_y'):.2f}, difference 95 % [{np.percentile(bo, 2.5):+.2f}, {np.percentile(bo, 97.5):+.2f}]")
