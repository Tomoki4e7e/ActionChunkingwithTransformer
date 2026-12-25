"""Next-contact goal check (see README.md for the question and the criteria written before running).
  python probe.py extract <④ checkpoint> [--pilot]   frozen ④ image features -> cache/ (removed by `clean`)
  python probe.py run [--pilot]                      fit on the 100 training demos, evaluate -> out/
  python probe.py clean                              remove cache/
Label per hand: for every frame while that hand is open (width >= 25 mm), the arm pose (7 joints) at its first LATER close whose touch
0.8-2.3 s after closing is 'grasp' (reach_set_eval.contact_label); empty / light / no-touch closes are skipped. No label while holding
or when no later firm contact exists. Target dq = goal - current pose. Inputs: frozen ④ image features (pooled input_proj tokens) +
both arm poses + which hand; never the gripper width or the touch."""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
import os
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
FEATS = os.environ.get('PROBE_FEATS', '')        # '' = ④ (main check), 'off' = OFF16K, 'dinov2' = DINOv2 ViT-S/14 (exploratory, README)
CACHE, OUT = (HERE / 'cache', HERE / 'out') if not FEATS else (HERE / f'cache_{FEATS}', HERE / 'out' / FEATS)
sys.path[:0] = [str(ROOT / 'analysis/reaim_diagnosis')]
FOLDS = json.load(open(ROOT / 'analysis/regrasp_folds/folds.json')); REGRASP = {n for g in 'AB' for _, n in FOLDS[g]}
PILOT = '--pilot' in sys.argv
POSE = [*range(7), *range(9, 16)]


def labels(S, side, D):
    """goal index per frame (-1 = none), the closes of this hand."""
    c = D.closes(S, side); out = np.full(len(S), -1); open_ = S[:, D.WIDTH[side]] >= .025; prev = 0
    for k, end, lab in c:
        if lab == 'grasp':
            idx = np.arange(prev, k); out[idx[open_[idx]]] = k
            prev = end            # a non-grasp close does not end the search: frames before it also aim at the later firm contact
    return out, c


TEMPS = (1., 5.)


def image_features(p, imgs):
    """-> dict pool (mean+max over cells, 1024), ss<T> (spatial softmax: expected x, y per channel in [-1, 1], 1024) of ④'s
    projected feature map (B, 512, H, W); x runs along W (image columns, left -> right), y along H (rows, top -> bottom)."""
    import torch
    out = {k: [] for k in ['pool'] + [f'ss{t:g}' for t in TEMPS]}
    for a in range(0, len(imgs), 64):
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(imgs[a:a + 64])).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
            maps, _ = p.backbone(p.model.image_input(x)[:, 0]); f = p.model.model.input_proj(maps[0])          # (B, C, H, W)
            B, C, Hh, Ww = f.shape; flat = f.flatten(2)
            out['pool'].append(torch.cat([flat.mean(2), flat.amax(2)], 1).float().cpu().numpy())
            ys, xs = torch.meshgrid(torch.linspace(-1, 1, Hh, device=f.device), torch.linspace(-1, 1, Ww, device=f.device), indexing='ij')
            for t in TEMPS:
                w = torch.softmax(flat / t, 2)
                out[f'ss{t:g}'].append(torch.cat([(w * xs.flatten()).sum(2), (w * ys.flatten()).sum(2)], 1).float().cpu().numpy())
    return {k: np.concatenate(v).astype(np.float16) for k, v in out.items()}


def feature_source(p):
    """imgs -> feature dict, for the selected image features (the policy p stays ④: its plans are a baseline)."""
    if not FEATS:
        return lambda imgs: image_features(p, imgs)
    if FEATS == 'off':
        import diagnose as D
        q = D.policy('off'); return lambda imgs: image_features(q, imgs)
    if FEATS == 'dinov2':
        return dino_features()
    raise ValueError(FEATS)


def readout(f, out):
    """f (B, C, H, W) -> append pool and spatial-softmax readouts to out (same as image_features)."""
    import torch
    B, C, Hh, Ww = f.shape; flat = f.flatten(2)
    out['pool'].append(torch.cat([flat.mean(2), flat.amax(2)], 1).float().cpu().numpy())
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, Hh, device=f.device), torch.linspace(-1, 1, Ww, device=f.device), indexing='ij')
    for t in TEMPS:
        w = torch.softmax(flat / t, 2)
        out[f'ss{t:g}'].append(torch.cat([(w * xs.flatten()).sum(2), (w * ys.flatten()).sum(2)], 1).float().cpu().numpy())


def dino_features():
    """Frozen DINOv2 ViT-S/14 (facebook/dinov2-small): 240 x 320 images resized to 238 x 322 -> 17 x 23 patch tokens (384 channels)."""
    import torch, torch.nn.functional as F
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained('facebook/dinov2-small', token=False).cuda().eval()
    mean, std = torch.tensor([.485, .456, .406], device='cuda')[:, None, None], torch.tensor([.229, .224, .225], device='cuda')[:, None, None]
    def run(imgs):
        out = {k: [] for k in ['pool'] + [f'ss{t:g}' for t in TEMPS]}
        for a in range(0, len(imgs), 32):
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(imgs[a:a + 32])).permute(0, 3, 1, 2).float().div(255).cuda()
                x = (F.interpolate(x, size=(238, 322), mode='bilinear', align_corners=False) - mean) / std
                tok = m(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]          # (B, 17 * 23, 384)
                readout(tok.transpose(1, 2).reshape(len(x), -1, 17, 23), out)
        return {k: np.concatenate(v).astype(np.float16) for k, v in out.items()}
    return run


def sanity(ckpt):
    """Spatial-softmax axes: a left-right mirrored image must flip x (negative correlation) and keep y."""
    import diagnose as D
    p = D.policy(ckpt); e = D.episode('test', '2026-12-03-12-01-00_sock_7.5cm'); imgs = [e['img'](t) for t in range(0, 300, 30)]
    a, b = image_features(p, imgs), image_features(p, [np.ascontiguousarray(i[:, ::-1]) for i in imgs])
    for t in TEMPS:
        k = f'ss{t:g}'; A, B = a[k].astype(np.float32), b[k].astype(np.float32)
        print(k, 'corr x vs mirrored x %+.2f, y vs mirrored y %+.2f' % (np.corrcoef(A[:, :512].ravel(), B[:, :512].ravel())[0, 1], np.corrcoef(A[:, 512:].ravel(), B[:, 512:].ravel())[0, 1]),
              'spread of x over channels %.2f' % A[:, :512].std())


def extract(ckpt):
    import torch; import diagnose as D
    torch.set_num_threads(3); p = D.policy(ckpt); CACHE.mkdir(exist_ok=True); n = 0; feats = feature_source(p)
    for sp in ('train', 'test', 'eval'):
        n = 0
        for split, ep, side, T, c in D.demo_regrasps((sp,)):
            if PILOT and n >= {'train': 12, 'test': 8, 'eval': 4}[sp]: break
            e = D.episode(split, ep); S = e['S'].astype(np.float64); g, cl = labels(S, side, D)
            step = 3 if sp == 'train' else 1
            ts = np.flatnonzero(g >= 0)[::step]
            if not len(ts): continue
            first = cl[0][0] if cl else T
            feat = feats([e['img'](int(t)) for t in ts])
            plan = D.plan(p, S, e['img'], ts)[:, -1, D.ARM[side]] if sp != 'train' else np.zeros((len(ts), 7))
            miss = np.full(len(ts), -1)                  # the missed close (non-grasp) before this frame, if any, since the last firm contact
            for k, end, lab in cl:
                if lab != 'grasp': miss[(ts >= end) & (g[ts] > k)] = k
            np.savez(CACHE / f'{sp}__{ep}__{side}.npz', **feat, pose=S[ts][:, POSE].astype(np.float32), ts=ts, goal=g[ts], miss=miss,
                     goal_pose=S[g[ts]][:, D.ARM[side]], miss_pose=np.where(miss[:, None] >= 0, S[np.maximum(miss, 0)][:, D.ARM[side]], np.nan),
                     now=S[ts][:, D.ARM[side]], plan=plan, first=first, left_closed=S[ts, 7] < .025, closes=np.array([(k, e_, lab == 'grasp') for k, e_, lab in cl]).reshape(-1, 3))
            n += 1
    # real empty closes of the OFF16K runs (secondary test)
    from evaluate import PX, grasp_offset
    goal = grasp_offset(); rows = []
    for src, ep, side, k, lab, S, img in D.close_samples():
        if src != 'real' or lab != 'empty': continue
        if PILOT and len(rows) >= 3: break
        rows.append(ep)
        geom = np.load(ROOT / 'analysis/progress_act/feat' / f'{src}__{ep}.npz')['geom']; need = -(geom[k, 4 + 2 * D.H[side]:6 + 2 * D.H[side]] * PX - goal[side])
        ts = np.arange(k + 6, k + 13, 3); S = S.astype(np.float64)
        np.savez(CACHE / f'real__{ep}__{side}.npz', **feats([img(int(t)) for t in ts]), pose=S[ts][:, POSE].astype(np.float32),
                 now=S[ts][:, D.ARM[side]], need=need, plan=D.plan(p, S, img, ts)[:, -1, D.ARM[side]])
    print('cached', len(list(CACHE.glob('*.npz'))), 'files')


def load(sp):
    out = []
    for f in sorted(CACHE.glob(f'{sp}__*.npz')):
        _, ep, side = f.stem.split('__'); z = dict(np.load(f)); z.update(ep=ep, side=side); out.append(z)
    return out


REPS = ['pool'] + [f'ss{t:g}' for t in TEMPS] + [f'pool+ss{t:g}' for t in TEMPS]


def X(z, rep):
    """rep: one of REPS, or None for the pose-only predictor."""
    hand = np.tile([z['side'] == 'L', z['side'] == 'R'], (len(z['pose']), 1)).astype(np.float32)
    img = [z[k].astype(np.float32) for k in rep.split('+')] if rep else []
    return np.concatenate(img + [z['pose'], hand], 1)


def fit(train, rep, seed, choice=None, alphas=(1e-2, 1e-1, 1.)):
    """MLP (hyperparameters by 5-fold episode-wise CV inside the 100 training demos) -> fitted pipeline."""
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = np.concatenate([X(z, rep) for z in train]); y = np.concatenate([z['goal_pose'] - z['now'] for z in train]); grp = np.concatenate([[z['ep']] * len(z['pose']) for z in train])
    make = lambda a, it: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128,), alpha=a, max_iter=it, random_state=seed))
    best = choice
    for a in (alphas if choice is None else ()):
        for it in (100,):
            err = [np.sqrt(((make(a, it).fit(x[tr], y[tr]).predict(x[te]) - y[te]) ** 2).mean()) for tr, te in GroupKFold(5).split(x, y, grp)]
            if best is None or np.mean(err) < best[0]: best = (np.mean(err), a, it)
    return make(best[1], best[2]).fit(x, y), best


def run():
    import warnings; warnings.filterwarnings('ignore')
    OUT.mkdir(exist_ok=True, parents=True); train, held = load('train'), load('test') + load('eval')
    lab = pd.DataFrame([dict(split=sp, ep=z['ep'], side=z['side'], frames=len(z['pose'])) for sp in ('train', 'test', 'eval') for z in load(sp)])
    print('labelled frames (train every 3rd, others every frame):'); print(lab.groupby(['split', 'side']).frames.agg(['size', 'sum']).to_string())
    # representation and regularization chosen by 5-fold episode-wise CV inside the 100 training demos (seed 0) only
    cv = {rep: fit(train, rep, 0) for rep in REPS}
    print('CV inside the training demos (rmse rad, alpha, iterations):', {k: tuple(np.round(v[1], 4)) for k, v in cv.items()})
    REP = min(cv, key=lambda k: cv[k][1][0]); print('selected image representation:', REP)
    preds, sel, real = {}, {}, load('real')
    for image in (True, False):
        for seed in (0, 1, 2):
            rep = REP if image else None
            m, best = (cv[REP] if image and seed == 0 else fit(train, rep, seed, sel.get((image, 0)))); sel[(image, seed)] = best
            preds[(image, seed)] = {(z['ep'], z['side'], i): m.predict(X(z, rep)) for i, z in enumerate(held)} | \
                                   {('real', z['ep'], z['side']): m.predict(X(z, rep)) for z in real}
    print('fits (rmse rad, alpha, iterations):', {f"{REP if k[0] else 'pose only'} seed {k[1]}": tuple(np.round(v, 4)) for k, v in sel.items()})
    secondary = {rep: {(z['ep'], z['side'], i): cv[rep][0].predict(X(z, rep)) for i, z in enumerate(held)} for rep in REPS if rep != REP}
    mean_goal = {s: np.mean(np.concatenate([z['goal_pose'] for z in train if z['side'] == s]), 0) for s in 'LR'}
    fit_ = np.load(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz'); px = lambda s, q: q @ fit_[f"J_{'left' if s == 'L' else 'right'}"].T
    rms = lambda a: np.rad2deg(np.sqrt((a ** 2).mean(-1)))
    rows = []
    for i, z in enumerate(held):
        key = (z['ep'], z['side'], i); ens = {img: np.stack([preds[(img, s)][key] for s in (0, 1, 2)]) for img in (True, False)}
        cand = {'image+pose (3 seeds)': z['now'] + ens[True].mean(0), 'pose only (3 seeds)': z['now'] + ens[False].mean(0), 'stay': z['now'],
                'training mean grasp pose': np.tile(mean_goal[z['side']], (len(z['now']), 1)), '④ plan end (5 s)': z['plan']}
        cand.update({f'(secondary) {rep}, seed 0': z['now'] + v[key] for rep, v in secondary.items()})
        spread = rms(ens[True].std(0)); s = z['side']
        for name, g in cand.items():
            for j in range(len(z['now'])):
                after = z['miss'][j] >= 0; true = z['goal_pose'][j] - z['now'][j]; d = g[j] - z['now'][j]
                rows.append(dict(ep=z['ep'], side=s, kind='after a miss' if after else ('ordinary reach' if z['ep'] not in REGRASP else 'regrasp demo, first reach'),
                                 left_closed=bool(z['left_closed'][j]), predictor=name, to_next=rms(g[j] - z['goal_pose'][j]), to_mean=rms(g[j] - mean_goal[s]), goal_to_mean=rms(z['goal_pose'][j] - mean_goal[s]), goal_dist=rms(z['goal_pose'][j] - z['now'][j]),
                                 to_missed=rms(g[j] - z['miss_pose'][j]) if after else np.nan, correction=rms(z['goal_pose'][j] - z['miss_pose'][j]) if after else np.nan,
                                 cos=float(d @ true / (np.linalg.norm(d) * np.linalg.norm(true) + 1e-9)) if name != 'stay' else 0.,
                                 px_to_next=float(np.linalg.norm(px(s, g[j]) - px(s, z['goal_pose'][j]))), px_to_missed=float(np.linalg.norm(px(s, g[j]) - px(s, z['miss_pose'][j]))) if after else np.nan,
                                 steps_to_contact=int(z['goal'][j] - z['ts'][j]), spread_deg=float(spread[j])))
    d = pd.DataFrame(rows); d.to_csv(OUT / 'held_out_frames.csv', index=False, float_format='%.4g')
    rng = np.random.default_rng(0)
    def boot(g, f):
        e = g.groupby('ep'); eps = list(e.groups); vals = [f(g)] + [f(pd.concat([e.get_group(eps[k]) for k in rng.integers(0, len(eps), len(eps))])) for _ in range(1000)]
        return '%+.2f [%+.2f, %+.2f]' % (vals[0], *np.percentile(vals[1:], [2.5, 97.5]))
    epmean = lambda col: (lambda g: g.groupby('ep')[col].mean().mean())
    miss = d[d.kind == 'after a miss']
    print(f"\n== main test: after a miss (regrasp demos, {miss.ep.nunique()} episodes, {len(miss[miss.predictor == 'stay'])} frames); per hand and pooled")
    print('   real correction d(missed, next): median %.1f deg RMS' % miss[miss.predictor == 'stay'].correction.median())
    for side in ('L', 'R', 'both'):
        g0 = miss if side == 'both' else miss[miss.side == side]
        for name, g in g0.groupby('predictor', sort=False):
            if not len(g): continue
            print(f"   {side:4s} {name:26s} eps {g.ep.nunique():2d}  d(goal,missed)-d(goal,next) deg {boot(g.assign(m=g.to_missed - g.to_next), epmean('m'))}"
                  f"  d(goal,next) {g.to_next.mean():.1f}  cos {boot(g, epmean('cos'))}  px d(missed)-d(next) {boot(g.assign(m=g.px_to_missed - g.px_to_next), epmean('m'))}")
    a, b = (miss[miss.predictor == k].reset_index(drop=True) for k in ('image+pose (3 seeds)', 'pose only (3 seeds)'))
    print('   image+pose minus pose only, cosine:', boot(a.assign(m=a.cos - b.cos), epmean('m')))
    for lc, g in miss[(miss.side == 'R') & (miss.predictor == 'image+pose (3 seeds)')].groupby('left_closed'):
        print(f"   right hand, left {'holding' if lc else 'open'}: frames {len(g)}, eps {g.ep.nunique()}, d(missed)-d(next) {(g.to_missed - g.to_next).mean():+.2f}, cos {g.cos.mean():+.2f}")
    ordn = d[(d.kind == 'ordinary reach') & (d.steps_to_contact <= 20)]
    print('\n== ordinary held-out reaches, last 2 s before contact (error of the goal, deg RMS; decidability)')
    print(ordn.groupby('predictor', sort=False).agg(eps=('ep', 'nunique'), to_next=('to_next', 'mean'), cos=('cos', 'mean'), spread=('spread_deg', 'mean')).round(2).to_string())
    print('   undecidable if the median real correction (%.1f) < the image+pose error here (%.1f)' % (miss[miss.predictor == 'stay'].correction.median(), ordn[ordn.predictor == 'image+pose (3 seeds)'].to_next.mean()))
    print('   uncertainty: image+pose spread over seeds after a miss %.2f vs ordinary reaches %.2f deg' % (miss[miss.predictor.str.startswith('image')].spread_deg.mean(), ordn[ordn.predictor.str.startswith('image')].spread_deg.mean()))
    rr = []
    for z in load('real'):
        for name, dq in (('image+pose', np.mean([preds[(True, s)][('real', z['ep'], z['side'])] for s in (0, 1, 2)], 0)), ('pose only', np.mean([preds[(False, s)][('real', z['ep'], z['side'])] for s in (0, 1, 2)], 0)), ('④ plan end', z['plan'] - z['now'])):
            mv = px(z['side'], dq).mean(0); rr.append(dict(run=z['ep'], side=z['side'], predictor=name, cos=float(mv @ z['need'] / (np.linalg.norm(mv) * np.linalg.norm(z['need']) + 1e-9)), move=float(np.linalg.norm(mv)), need=float(np.linalg.norm(z['need']))))
    r = pd.DataFrame(rr); r.to_csv(OUT / 'real_misses.csv', index=False, float_format='%.4g')
    print('\n== secondary: real empty closes, predicted move in the image against the needed correction (OFF16K offset estimate)')
    print(r.groupby(['predictor', 'side']).agg(closes=('cos', 'size'), cos_mean=('cos', 'mean'), share_cos_pos=('cos', lambda x: (x > 0).mean()), move_px=('move', 'median'), need_px=('need', 'median')).round(2).to_string())
    print('main verdict uses', REP); spot(held, preds)


def spot(held, preds):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    pick = [i for i, z in enumerate(held) if z['ep'] in REGRASP and (z['miss'] >= 0).any()][:4]
    fig, ax = plt.subplots(len(pick), 1, figsize=(8, 2.4 * len(pick)), squeeze=False)
    for a, i in zip(ax[:, 0], pick):
        z = held[i]; g = z['now'] + np.mean([preds[(True, s)][(z['ep'], z['side'], i)] for s in (0, 1, 2)], 0)
        r = lambda q: np.rad2deg(np.sqrt(((q - z['goal_pose']) ** 2).mean(1)))
        a.plot(z['ts'], r(z['now']), label='current pose', color='0.5'); a.plot(z['ts'], r(g), label='predicted goal', color='C0')
        m = z['miss'] >= 0; a.plot(z['ts'][m], np.rad2deg(np.sqrt(((z['miss_pose'][m] - z['goal_pose'][m]) ** 2).mean(1))), '.', color='C3', ms=3, label='missed pose')
        for k, e_, ok in z['closes']: a.axvspan(k, e_, color='C2' if ok else 'C3', alpha=.15)
        a.set_title(f"{z['ep']} {z['side']}  (distance to the pose grasped next; green = firm close, red = miss)", fontsize=8); a.set_ylabel('deg RMS')
    ax[0, 0].legend(fontsize=7); ax[-1, 0].set_xlabel('frame'); fig.tight_layout(); fig.savefig(OUT / 'spot_check.png', dpi=110); print('spot check ->', OUT / 'spot_check.png')


if __name__ == '__main__':
    {'extract': lambda: extract(sys.argv[2]), 'sanity': lambda: sanity(sys.argv[2]), 'run': run, 'clean': lambda: shutil.rmtree(CACHE, ignore_errors=True)}[sys.argv[1]]()
