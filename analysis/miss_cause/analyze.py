"""Miss cause analysis (README.md, written before running).  python analyze.py  -> out/*.csv, out/*.png, printed summary
Pose at a close = the recorded state at the first frame with width < 25 mm (demos: reach_set_eval contact labels via
reaim_diagnosis.closes; robot: analysis/empty_regrasp/closes.csv). Image gripper position = opening - (opening - gripper) of the
mask geometry (analysis/progress_act/feat/*.npz 'geom', image-left gripper = robot left arm, validated in geometry.py fit)."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = HERE / 'out'; FEAT = ROOT / 'analysis/progress_act/feat'
sys.path[:0] = [str(HERE), str(ROOT / 'analysis/reaim_diagnosis'), str(ROOT / 'src')]
import geometry as G
import diagnose as D
PX = np.array([32., 24.]); H = {'L': 0, 'R': 1}; rng = np.random.default_rng(0)
FOLDS = json.load(open(ROOT / 'analysis/regrasp_folds/folds.json')); REGRASP = {n for g in 'AB' for _, n in FOLDS[g]}
fk = G.FK('v5'); cam = np.load(OUT / 'camera.npz', allow_pickle=True)
P = G.Cam(cam['cam']) if 'cam' in cam else None
VALID = bool(np.median(cam['held_out_err']) <= 8)      # README: FK + camera trustworthy only if the held-out median error <= 8 px


def base_rot():
    """torso_link_3 -> base_link rotation with the torso joints at zero (assumption, stated): base x forward, y left, z up."""
    import xml.etree.ElementTree as ET
    root = ET.parse(G.URDF).getroot(); joints = {j.find('child').get('link'): j for j in root.findall('joint')}; link, m = 'torso_link_3', np.eye(4)
    while link != 'base_link':
        j = joints[link]; o = j.find('origin'); m = G.T([float(v) for v in o.get('xyz').split()], [float(v) for v in o.get('rpy').split()]) @ m; link = j.find('parent').get('link')
    return m[:3, :3]


RB = base_rot()


def img_pos(geom, t, side):
    g = geom[t]; op, off = g[2:4], g[4 + 2 * H[side]:6 + 2 * H[side]]
    return (op - off) * PX if (np.any(op != 0) and np.any(off != 0)) else np.full(2, np.nan)


def offset(geom, t, side):
    g = geom[t]; op, off = g[2:4], g[4 + 2 * H[side]:6 + 2 * H[side]]
    return off * PX if (np.any(op != 0) and np.any(off != 0)) else np.full(2, np.nan)


def state(S, geom, t, side, prev=None):
    """Descriptors of a hand at frame t (a close)."""
    q = S[t, G.ARM[side]]; B = fk.base(side, q[None])[0]; p = B[:3, 3] + B[:3, :3] @ np.array([.181, 0, -.04])
    pb = fk.point(side, S[max(0, t - 5):t + 1, G.ARM[side]]); speed = np.linalg.norm(np.diff(pb, axis=0), axis=1).mean() * 10 * 1000 if len(pb) > 1 else np.nan
    return dict(q=q, R=B[:3, :3], p=p, img=img_pos(geom, t, side), off=offset(geom, t, side), open_mm=1000 * S[max(0, t - 10):t, G.WIDTH[side]].max() if t > 0 else np.nan, speed_mm_s=speed)


def delta(a, b):
    """Components of the change a -> b (the successful close minus the missed one)."""
    d = b['p'] - a['p']; out = {f'base_{k}_mm': 1000 * v for k, v in zip('xyz', RB @ d)}                       # x forward, y left, z up (torso at zero)
    out.update({f'grip_{k}_mm': 1000 * v for k, v in zip(('approach', 'lateral', 'normal'), a['R'].T @ d)})     # gripper base axes at the miss
    from scipy.spatial.transform import Rotation
    rv = np.rad2deg(Rotation.from_matrix(a['R'].T @ b['R']).as_rotvec()); out.update({f'rot_{k}_deg': v for k, v in zip(('approach', 'lateral', 'normal'), rv)}); out['rot_deg'] = float(np.linalg.norm(rv))
    if P is not None:
        C = P.C; ray = (a['p'] + b['p']) / 2 - C; ray /= np.linalg.norm(ray); Rc = P.R
        ix = Rc[0] - (Rc[0] @ ray) * ray; ix /= np.linalg.norm(ix); iy = Rc[1] - (Rc[1] @ ray) * ray; iy /= np.linalg.norm(iy)
        out.update(cam_depth_mm=1000 * d @ ray, cam_x_mm=1000 * d @ ix, cam_y_mm=1000 * d @ iy, depth_share=float((d @ ray) ** 2 / max(d @ d, 1e-12)))
    out.update(img_dx_px=b['img'][0] - a['img'][0], img_dy_px=b['img'][1] - a['img'][1], joint_rms_deg=float(np.rad2deg(np.sqrt(((b['q'] - a['q']) ** 2).mean()))),
               open_change_mm=b['open_mm'] - a['open_mm'], speed_change_mm_s=b['speed_mm_s'] - a['speed_mm_s'], dist_mm=1000 * np.linalg.norm(d))
    return out


def boot(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return np.nan, np.nan, np.nan, len(x)
    b = [rng.choice(x, len(x)).mean() for _ in range(4000)]; return x.mean(), *np.percentile(b, [2.5, 97.5]), len(x)


def demos():
    """Human: every non-grasp close followed by a later firm close of the same hand (regrasp), and first firm grasps of ordinary demos."""
    reg, first = [], []
    for sp, ep, side, T, c in D.demo_regrasps():
        S = np.load(FEAT / f'demo_{sp}__{ep}.npz'); geom, J = S['geom'], S['joint'].astype(np.float64); pos = float(re.search(r'_([0-9.]+)cm', ep).group(1))
        for j, (k, end, lab) in enumerate(c):
            if lab != 'grasp':
                nxt = next(((k2, e2) for k2, e2, l2 in c[j + 1:] if l2 == 'grasp'), None)
                if nxt: a, b = state(J, geom, k, side), state(J, geom, nxt[0], side); reg.append(dict(split=sp, ep=ep, side=side, pos=pos, miss=k, success=nxt[0], label=lab, wait_s=(nxt[0] - end) / 10, in_regrasp_set=ep in REGRASP, miss_off_x=a['off'][0], miss_off_y=a['off'][1], succ_off_x=b['off'][0], succ_off_y=b['off'][1], **delta(a, b)))
        g = next((k for k, _, l in c if l == 'grasp'), None)
        if g is not None and ep not in REGRASP:
            s = state(J, geom, g, side); first.append(dict(split=sp, ep=ep, side=side, pos=pos, t=g, first_close_label=c[0][2], **{f'p{k}': v for k, v in zip('xyz', RB @ s['p'])}, img_x=s['img'][0], img_y=s['img'][1], off_x=s['off'][0], off_y=s['off'][1], open_mm=s['open_mm'], speed_mm_s=s['speed_mm_s'], **{f'q{i}': v for i, v in enumerate(s['q'])}))
    return pd.DataFrame(reg), pd.DataFrame(first)


def normal_sd(first):
    """Pooled within-placement SD of the first firm grasp per hand (ordinary demos): the 'normal grasp-to-grasp variation'."""
    out = {}
    for side, g in first.groupby('side'):
        dev = lambda col: np.sqrt(np.nanmean([(v - g[g.pos == p][col].mean()) ** 2 for p, v in zip(g.pos, g[col])]))
        out[side] = dict(base_x_mm=1000 * dev('px'), base_y_mm=1000 * dev('py'), base_z_mm=1000 * dev('pz'), img_dx_px=dev('img_x'), img_dy_px=dev('img_y'), open_change_mm=dev('open_mm'), speed_change_mm_s=dev('speed_mm_s'),
                         dist_mm=1000 * np.sqrt(dev('px') ** 2 + dev('py') ** 2 + dev('pz') ** 2), n=len(g))
    return out


def robot(first):
    cl = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv'); rows = []
    demo_mean = first.groupby(['side', 'pos'])[['px', 'py', 'pz', 'img_x', 'img_y', 'off_x', 'off_y']].mean()
    for r in cl.itertuples():
        f = FEAT / f'real__eval_{r.run}.npz'
        if not f.is_file() or r.label not in ('empty', 'grasp'): continue
        z = np.load(f); J, geom = z['joint'].astype(np.float64), z['geom']; side, k = r.side, int(r.close); pos = float(re.search(r'_([0-9.]+)cm', r.run).group(1))
        s = state(J, geom, k, side); pb = RB @ s['p']
        inf = pd.read_csv(ROOT / 'output/online' / f'eval_{r.run}' / 'inference.csv', usecols=lambda c: c.startswith(('left_arm/', 'right_arm/')))
        cmd = inf.to_numpy(np.float64)[:, :7] if side == 'L' else inf.to_numpy(np.float64)[:, 7:14]
        trk = np.rad2deg(np.sqrt(((cmd[max(0, k - 4):k] - J[max(1, k - 3):k + 1, G.ARM[side]]) ** 2).mean())) if k > 4 else np.nan
        pc = fk.point(side, cmd[k - 1:k]); trk_mm = 1000 * np.linalg.norm(pc[0] - s['p'])
        op0 = geom[10, 2:4] * PX if np.any(geom[10, 2:4]) else np.full(2, np.nan); opk = geom[k, 2:4] * PX if np.any(geom[k, 2:4]) else np.full(2, np.nan)
        dm = demo_mean.loc[(side, pos)] if (side, pos) in demo_mean.index else None
        rows.append(dict(run=r.run, side=side, pos=pos, n=r.n, label=r.label, kind='staged' if re.search('miss|shallow', r.run) else 'natural', regrasp_mode=bool(re.search('r[12]bin', r.run)),
                         off_x=s['off'][0], off_y=s['off'][1], img_x=s['img'][0], img_y=s['img'][1], open_x=opk[0], open_y=opk[1], open_shift_px=float(np.linalg.norm(opk - op0)),
                         vs_demo_x_mm=1000 * (pb[0] - dm.px) if dm is not None else np.nan, vs_demo_y_mm=1000 * (pb[1] - dm.py) if dm is not None else np.nan, vs_demo_z_mm=1000 * (pb[2] - dm.pz) if dm is not None else np.nan,
                         vs_demo_off_x=s['off'][0] - dm.off_x if dm is not None else np.nan, vs_demo_off_y=s['off'][1] - dm.off_y if dm is not None else np.nan,
                         track_deg=trk, track_mm=trk_mm, open_mm=s['open_mm'], speed_mm_s=s['speed_mm_s']))
    return pd.DataFrame(rows)


def report(reg, first, rob):
    sd = normal_sd(first); lines = []
    pr = lambda s: (print(s), lines.append(s))
    pr(f'FK/camera validation: held-out median reprojection {np.median(cam["held_out_err"]):.1f} px -> {"trustworthy" if VALID else "NOT trustworthy by the README rule (> 8 px): depth cannot be separated; FK numbers are descriptive only"}')
    r = reg[reg.in_regrasp_set]; pr(f'\n== human regrasps: {len(r)} miss -> success pairs in {r.ep.nunique()} episodes (L {r[r.side == "L"].ep.nunique()}, R {r[r.side == "R"].ep.nunique()}); other demos with such pairs: {reg[~reg.in_regrasp_set].ep.nunique()}')
    pr('   normal variation (SD of the first firm grasp at the same placement, ordinary demos): ' + '; '.join(f'{s}: n={v["n"]} ' + ', '.join(f'{k} {v[k]:.1f}' for k in ('base_x_mm', 'base_y_mm', 'base_z_mm', 'dist_mm', 'img_dx_px', 'img_dy_px', 'open_change_mm')) for s, v in sd.items()))
    comps = ['img_dx_px', 'img_dy_px', 'base_x_mm', 'base_y_mm', 'base_z_mm', 'grip_approach_mm', 'grip_lateral_mm', 'grip_normal_mm', 'cam_depth_mm', 'cam_x_mm', 'cam_y_mm', 'rot_approach_deg', 'rot_lateral_deg', 'rot_normal_deg', 'rot_deg', 'open_change_mm', 'speed_change_mm_s', 'wait_s', 'dist_mm', 'joint_rms_deg', 'depth_share']
    rows = []
    for side in ('L', 'R', 'both'):
        g = r if side == 'both' else r[r.side == side]; per = g.groupby(['ep', 'side'])[[c for c in comps if c in g]].mean()
        for c in per:
            m, lo, hi, n = boot(per[c]); s = sd.get(side, {}).get(c, np.nan) if side != 'both' else np.nan; v = per[c].dropna()
            rows.append(dict(hand=side, component=c, mean=m, lo=lo, hi=hi, eps=n, same_sign=float(max((v > 0).mean(), (v < 0).mean())) if len(v) else np.nan, median_abs=v.abs().median(), normal_sd=s, abs_over_sd=v.abs().median() / s if s == s and s else np.nan))
    t = pd.DataFrame(rows); t.to_csv(OUT / 'human_components.csv', index=False, float_format='%.3g')
    for side, g in t.groupby('hand', sort=False):
        pr(f'   hand {side}:'); [pr(f"     {x.component:18s} {x.mean:+7.2f} [{x.lo:+7.2f}, {x.hi:+7.2f}] eps {x.eps}  same sign {x.same_sign:.0%}  median |d| {x.median_abs:.2f}" + (f'  /normal SD {x.abs_over_sd:.2f}' if x.abs_over_sd == x.abs_over_sd else '')) for x in g.itertuples()]
    for side in 'LR':
        g = r[r.side == side].groupby('ep')[['img_dx_px', 'img_dy_px']].mean().dropna(); u = g.to_numpy() / np.linalg.norm(g.to_numpy(), axis=1, keepdims=True)
        g3 = r[r.side == side].groupby('ep')[['base_x_mm', 'base_y_mm', 'base_z_mm']].mean().dropna(); u3 = g3.to_numpy() / np.linalg.norm(g3.to_numpy(), axis=1, keepdims=True)
        pr(f'   direction consistency {side}: mean resultant length image {np.linalg.norm(u.mean(0)):.2f} (n={len(u)}), 3D {np.linalg.norm(u3.mean(0)):.2f}; offset to the opening at the miss {r[r.side == side][["miss_off_x", "miss_off_y"]].median().round(1).tolist()} px, at the success {r[r.side == side][["succ_off_x", "succ_off_y"]].median().round(1).tolist()} px, ordinary first grasps {first[first.side == side][["off_x", "off_y"]].median().round(1).tolist()} px')
    pr('\n== robot closes (first close n=1 unless noted): offset opening - gripper in px at the close (x right, y down), pose vs demo grasps at the same placement (torso-zero base axes, mm), tracking error')
    first_ = rob[rob.n == 1]
    for (kind, side, label), g in first_.groupby(['kind', 'side', 'label']):
        b = lambda c: '%+.1f [%+.1f, %+.1f]' % boot(g.groupby('run')[c].mean())[:3]
        pr(f'   {kind:7s} {side} {label:5s} n={len(g):2d}  off_x {b("off_x")}  off_y {b("off_y")}  |  vs demo x {b("vs_demo_x_mm")} y {b("vs_demo_y_mm")} z {b("vs_demo_z_mm")} mm  |  track {g.track_deg.median():.2f} deg / {g.track_mm.median():.1f} mm  opening moved {g.open_shift_px.median():.1f} px  open {g.open_mm.median():.0f} mm')
    for side in 'LR':
        d = first[first.side == side]; pr(f'   demo first firm grasps {side}: n={len(d)} off_x {d.off_x.median():+.1f} off_y {d.off_y.median():+.1f} px (median), |off_y| {d.off_y.abs().median():.1f}')
    later = rob[rob.n > 1]
    for (side, label), g in later.groupby(['side', 'label']): pr(f'   later re-closes {side} {label}: n={len(g)} runs {g.run.nunique()}  off_x {g.off_x.median():+.1f} off_y {g.off_y.median():+.1f} px; spread of re-close position within a run (px SD) {g.groupby("run")[["img_x", "img_y"]].std().mean().round(1).tolist()}')
    (OUT / 'summary.txt').write_text('\n'.join(lines) + '\n')


def figure(reg, first, rob):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for i, side in enumerate('LR'):
        a = ax[i]; d = first[first.side == side]; a.scatter(d.off_x, d.off_y, s=8, color='0.7', label='demo first firm grasps')
        r = reg[reg.in_regrasp_set & (reg.side == side)]
        for x in r.itertuples(): a.annotate('', (x.succ_off_x, x.succ_off_y), (x.miss_off_x, x.miss_off_y), arrowprops=dict(arrowstyle='->', color='C0', lw=1))
        a.scatter(r.miss_off_x, r.miss_off_y, s=14, color='C0', label='human miss -> regrasp')
        q = rob[(rob.n == 1) & (rob.side == side)]
        for (kind, label), g in q.groupby(['kind', 'label']):
            a.scatter(g.off_x, g.off_y, s=16, marker={'empty': 'x', 'grasp': 'o'}[label], color={'staged': 'C3', 'natural': 'C2'}[kind], facecolors='none' if label == 'grasp' else None, label=f'robot {kind} {label}')
        a.axhline(0, color='0.85', lw=.5); a.axvline(0, color='0.85', lw=.5); a.invert_yaxis(); a.set_title(f'{side} hand: opening - gripper at the close (px)', fontsize=9); a.set_xlabel('x (right)'); a.set_ylabel('y (down)')
    ax[0].legend(fontsize=6)
    h = pd.read_csv(OUT / 'human_components.csv'); h = h[(h.hand != 'both') & h.component.isin(['img_dx_px', 'img_dy_px', 'base_x_mm', 'base_y_mm', 'base_z_mm', 'grip_approach_mm', 'cam_depth_mm'])]
    for j, (side, g) in enumerate(h.groupby('hand')):
        y = np.arange(len(g)) + .2 * j; ax[2].errorbar(g['mean'], y, xerr=[g['mean'] - g.lo, g.hi - g['mean']], fmt='o', ms=3, label=f'{side} hand', color=f'C{j}')
    ax[2].set_yticks(np.arange(len(g)) + .1); ax[2].set_yticklabels(g.component, fontsize=7); ax[2].axvline(0, color='0.5', lw=.5); ax[2].set_title('human correction (success - miss), episode mean, 95 % CI\n(mm rows: FK not validated, sign of grip_approach flips with the URDF variant)', fontsize=8); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'miss_cause.png', dpi=130); print('figure ->', OUT / 'miss_cause.png')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True); reg, first = demos(); rob = robot(first)
    reg.to_csv(OUT / 'human_regrasps.csv', index=False, float_format='%.4g'); first.to_csv(OUT / 'demo_first_grasps.csv', index=False, float_format='%.4g'); rob.to_csv(OUT / 'robot_closes.csv', index=False, float_format='%.4g')
    report(reg, first, rob); figure(reg, first, rob)
