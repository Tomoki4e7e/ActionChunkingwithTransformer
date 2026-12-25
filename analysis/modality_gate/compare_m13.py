"""⑬ (hand split) against ④ and ⑥: torque-corrected rollouts, held-out demo errors, right-arm following, plan after an empty close.
-> printed and out/compare_m13.txt (one seed each)."""
import re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; PA, RD, OUT = ROOT / 'analysis/progress_act/out', ROOT / 'analysis/reaim_diagnosis/out', Path(__file__).resolve().parent / 'out'
M = {'④': ('m4_nogeom_noattn', 'm4_nogeom_noattn_goalret', 'plain'), '⑥': ('m6_nogeom_noattn_tacdrop', 'm6_nogeom_noattn_tacdrop_rectorque', 'plain'),
     '⑬': ('m13_hand_split', 'm13_hand_split_goalret', 'plain'), '⑬+return': ('m13_hand_split', 'm13_hand_split_goalret', 'return'), '④+return': ('m4_nogeom_noattn', 'm4_nogeom_noattn_goalret', 'return')}
out = []
prep = lambda d: d.assign(op=d.open >= 0, b=d.back >= .3, near=d.err1 < d.err0 - 2)
out.append('== torque-corrected rollout (image frozen at the close, perfect tracking)')
for tag, (name, roll, cfg) in M.items():
    p = PA / f'{roll}_rollout.csv'
    if not p.is_file(): out.append(f'{tag}: missing {p.name}'); continue
    d = prep(pd.read_csv(p)); d = d[d.config == cfg]; pr = d[d['mode'] == 'miss'].merge(d[d['mode'] == 'ctrl'], on=['run', 'side'], suffixes=('_m', '_c')); r = d[d['mode'] == 'real']
    out.append(f"{tag:9s} synthetic miss: opens {pr.op_m.sum()}/{len(pr)}, backs off {pr.b_m.sum()}, nearer {pr.near_m.sum()} | firm: wrong opens {pr.op_c.sum()}/{len(pr)}, backs off {pr.b_c.sum()} | "
               f"discrimination {pr.b_m.mean() - pr.b_c.mean():.2f} | real misses: opens {r.op.sum()}/{len(r)}, back {r.b.sum()}, back & nearer {(r.b & r.near).sum()}, px {r.err0.median():.1f}->{r.err1.median():.1f} | "
               f"other arm {d.other_travel.median():.1f} deg, max jump {d.jump.max():.1f} deg")
out.append('\n== held-out demos: arm error (deg) and gripper wrong rate by hands holding (0 / 1 / 2)')
for tag, (name, _, cfg) in M.items():
    if cfg != 'plain': continue
    p = PA / f'{name}_demos.csv'
    if not p.is_file(): out.append(f'{tag}: missing'); continue
    d = pd.read_csv(p); t = d.groupby('hands')[['arm_deg', 'grip_wrong']].mean(); tt = d[d.split == 'demo_test'].groupby('hands').arm_deg.mean()
    out.append(f"{tag:9s} arm {' / '.join(f'{v:.2f}' for v in t.arm_deg)} (test split two hands {tt.get(2, np.nan):.2f}); grip wrong {' / '.join(f'{v:.3f}' for v in t.grip_wrong)}")
out.append('\n== right-arm following (reach gain) and plan after an empty close (held-out)')
for tag, (name, _, cfg) in M.items():
    if cfg != 'plain': continue
    f = PA / f'{name}.txt'; txt = f.read_text() if f.is_file() else ''
    lines = [l for l in txt.splitlines() if re.match(r'(demo_test|real) \d+ gain', l)]; reach = ' | '.join(l.split(' left')[0] for l in lines) if lines else 'missing'
    g = RD / f'{name}_regrasp.csv'
    if g.is_file():
        d = pd.read_csv(g); h = d[d.split != 'train'].groupby('kind')[['cos', 'err_deg']].mean().round(2).to_dict('index')
        rg = '; '.join(f"{k}: cos {v['cos']}, err {v['err_deg']} deg" for k, v in h.items())
    else: rg = 'missing'
    out.append(f'{tag:9s} {reach}\n          {rg}')
txt = '\n'.join(out); print(txt); (OUT / 'compare_m13.txt').write_text(txt + '\n')
