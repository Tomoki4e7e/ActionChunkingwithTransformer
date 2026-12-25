"""⑪ (goal-conditioned arm plan) and the RETURN step against ④, with ⑨⑩ (regrasp demos in training) as the upper bound.
Torque-corrected rollouts, image frozen at the close, one seed. Paired by scene against ④ (plain)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; PA, RD = ROOT / 'analysis/progress_act/out', ROOT / 'analysis/reaim_diagnosis/out'
F = json.load(open(ROOT / 'analysis/regrasp_folds/folds.json')); A, B = ({n for _, n in F[g]} for g in 'AB')
rng = np.random.default_rng(0)
ci = lambda x: '%+.2f [%+.2f, %+.2f] (n=%d)' % (np.mean(x), *np.percentile([rng.choice(x, len(x)).mean() for _ in range(4000)], [2.5, 97.5]), len(x))
prep = lambda d: d.assign(op=d.open >= 0, b=d.back >= .3, near=d.err1 < d.err0 - 2, trig=d.get('trigger', pd.Series(-1, d.index)) >= 0)
R = {}
for tag, f, cfg in (('④', 'm4_nogeom_noattn_goalret', 'plain'), ('④+return', 'm4_nogeom_noattn_goalret', 'return'), ('⑪', 'm11_goal_act_goalret', 'plain'),
                    ('⑪+return', 'm11_goal_act_goalret', 'return'), ('⑨ (upper bound)', 'm9_regrasp_trainA_rectorque', 'plain'), ('⑩ (upper bound)', 'm10_regrasp_trainB_rectorque', 'plain')):
    p = PA / f'{f}_rollout.csv'
    if p.is_file(): d = pd.read_csv(p); R[tag] = prep(d[d.config == cfg])
ref = R['④']
print('== real empty closes (25) and synthetic miss / firm-grasp pairs (45)')
for tag, d in R.items():
    x = ref.merge(d, on=['run', 'side', 'mode'], suffixes=('_4', '_n')); real = x[x['mode'] == 'real']; m, c = (x[x['mode'] == k] for k in ('miss', 'ctrl'))
    gain = lambda a, b: f'{b.sum()} (+{(b & ~a).sum()}/-{(a & ~b).sum()} vs ④)'
    print(f"  {tag:16s} real: opens {gain(real.op_4, real.op_n)}, back {gain(real.b_4, real.b_n)}, back & nearer {gain(real.b_4 & real.near_4, real.b_n & real.near_n)}, "
          f"nearer {gain(real.near_4, real.near_n)}; px at re-close {real.err1_n.median():.1f} (at the miss {real.err0_n.median():.1f}); RETURN fired {real.trig_n.sum()}")
    print(f"  {'':16s} firm grasp: wrong opens {c.op_n.sum()}/{len(c)} (RETURN fired {c.trig_n.sum()}), backs off {c.b_n.sum()}; synthetic miss: opens {m.op_n.sum()}, backs off {m.b_n.sum()}, nearer {m.near_n.sum()}; "
          f"discrimination {m.b_n.mean() - c.b_n.mean():.2f}; other arm travel {x.other_travel_n.median():.1f} deg, max jump {x.jump_n.max():.1f} deg")
print('  (with RETURN the back-off is by construction; what matters is nearer = the re-close lands > 2 px closer to the opening than the miss)')

print('== held-out regrasp demos (diagnostic 3): plan direction after an empty close, all 12 regrasp episodes (none is in ⑪ training)')
r4, r11 = (pd.read_csv(RD / f'{k}_regrasp.csv') for k in ('m4_nogeom_noattn', 'm11_goal_act'))
for kind in ('open after empty close', 'reach before first close'):
    per = lambda q: (lambda g: g[g.actual_deg > .5].groupby('ep').agg(cos=('cos', 'mean'), px_cos=('px_cos', 'mean'), gain=('gain', 'median')).join(g.groupby('ep').err_deg.mean()))(q[(q.kind == kind) & q.ep.isin(A | B)])
    a, b = per(r4), per(r11); j = a.join(b, lsuffix='_4', rsuffix='_11', how='inner')
    print(f'  {kind}: {len(j)} episodes; ' + '; '.join(f'{v} ④ {j[v + "_4"].mean():.2f} -> ⑪ {j[v + "_11"].mean():.2f}, diff {ci((j[v + "_11"] - j[v + "_4"]).to_numpy())}' for v in ('cos', 'px_cos', 'gain', 'err_deg')))
f = ROOT / 'analysis/regrasp_folds/held_out_regrasp.csv'
if f.is_file():
    t = pd.read_csv(f); t = t[(t.kind == 'open after empty close') & (t.who == 'fold')]
    print(f'  upper bound (⑨⑩ on their held-out fold): cos {t.cos.mean():.2f}, px_cos {t.px_cos.mean():.2f}, n={len(t)}')

print('== arm error on held-out demos that are not regrasp demos (deg, per demo, paired against ④) and right-arm following')
a, b = (pd.read_csv(PA / f'{k}_demos.csv') for k in ('m4_nogeom_noattn', 'm11_goal_act'))
keep = lambda q: q[~q.ep.isin(A | B)].groupby(['ep', 'hands']).arm_deg.mean(); d = (keep(b) - keep(a)).unstack()
print('  ⑪ - ④: ' + ', '.join(f'{h} hands holding {ci(d[h].dropna().values)}' for h in (0, 1, 2)) + '   (2 hands holding = dressing phase)')
g2 = lambda q: q[~q.ep.isin(A | B) & (q.hands == 2)].grip_wrong.mean(); print(f'  dressing phase, gripper state wrong: ④ {g2(a):.3f}, ⑪ {g2(b):.3f}')
ra, rb = (pd.read_csv(PA / f'{k}_reach.csv') for k in ('m4_nogeom_noattn', 'm11_goal_act')); mm = ra.merge(rb, on=['src', 'name', 'pos'])
for src, g in mm.groupby('src'):
    gain = lambda q, c: np.polyfit(q.pos, q[c], 1)[0] / .1; bo = [gain(q, 'score_y') - gain(q, 'score_x') for q in (g.iloc[rng.integers(0, len(g), len(g))] for _ in range(2000)) if q.pos.nunique() > 1]
    print(f"  {src} right-arm following ④ {gain(g, 'score_x'):.2f} -> ⑪ {gain(g, 'score_y'):.2f}, difference 95 % [{np.percentile(bo, 2.5):+.2f}, {np.percentile(bo, 97.5):+.2f}]")

print('== goal swap (held-out demo frames with a goal): does the arm plan follow a goal taken from another demo?')
s = pd.read_csv(PA / 'm11_goal_act_goalswap.csv')
print(s.groupby(['step', 'side']).agg(frames=('gain', 'size'), eps=('ep', 'nunique'), gain_median=('gain', 'median'), goal_change=('goal_change_deg', 'median'), plan_change=('plan_change_deg', 'median'), v=('v', 'mean'), alpha=('alpha_mean', 'mean')).round(2).to_string())
print('  gain = plan change along the goal change / goal change (= v * alpha by construction of the conditioning; 0 = the goal is ignored)')
