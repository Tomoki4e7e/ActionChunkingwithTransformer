"""Where does 'tell an empty close from a grasp and move back to re-aim' fail: data, features or decoder? Offline only, nothing trained here.
  metrics            from analysis/progress_act/out/*_rollout.csv (no model): back-off after a miss vs after a firm grasp (paired scenes), aim
  data               how much of the training data shows an empty close followed by a re-aim (no model)
  regrasp <tag> name plans on the demonstrations at the moments after an empty close (re-aim) vs ordinary reaching, train vs held-out
  probe   <tag> name linear probes after the first close: empty vs firm and gripper-opening offset, from the image features and the decoder output
  swap    <tag> name real first closes: touch or image swapped between empty closes and firm grasps -> change of opening / back-off in the plan
tag: off | checkpoint path.   -> out/<name>_<mode>.csv"""
import csv, resource, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = HERE / 'out'
sys.path[:0] = [str(ROOT / 'analysis/progress_act'), str(ROOT / 'src')]
PA = ROOT / 'analysis/progress_act'
TAC, WIDTH, ARM, H = {'L': slice(126, 216), 'R': slice(36, 126)}, {'L': 7, 'R': 16}, {'L': slice(0, 7), 'R': slice(9, 16)}, {'L': 0, 'R': 1}
KEY = {'L': 'left', 'R': 'right'}
MODELS = ['off', 'm1_geom_tokens', 'm2_nogeom', 'm3_nogeom_tokens', 'm4_nogeom_noattn', 'm5_nogeom_noattn_tokens', 'm6_nogeom_noattn_tacdrop', 'm7_nogeom_noattn_handdrop03', 'm8_nogeom_noattn_tacdrop01']
rms = lambda x: np.sqrt((np.asarray(x) ** 2).mean(-1))


def closes(S, side):
    """Closes of one hand in a demonstration: [(close, reopen or T, label of the first 0.8-2.3 s)]."""
    from reach_set_eval import contact_label
    P = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
    x = S[:, WIDTH[side]] < .025; c = np.flatnonzero(x[1:] & ~x[:-1]) + 1; C = S[:, TAC[side]].astype(np.float64) - S[:5, TAC[side]].mean(0); out = []
    for k in c:
        o = np.flatnonzero(~x[k:]); end = k + int(o[0]) if len(o) else len(S); w0, w1 = min(k + 8, end - 1), min(k + 23, end)
        out.append((int(k), int(end), contact_label(C[w0:max(w1, w0 + 1)].mean(0), P[KEY[side] + '_u'])))
    return out


def demo_regrasps(splits=('train', 'test', 'eval')):
    """Demonstrations whose hand reopens after an empty close and closes again: (split, episode, side, close, reopen, next close)."""
    from progress_tokens import DATA
    for sp in splits:
        st = np.load(DATA / sp / 'robot_states.npy', mmap_mode='r'); L = np.diff(np.load(DATA / sp / 'episode_end.npy'), prepend=0)
        for i, e in enumerate(csv.DictReader((DATA / sp / 'episodes.csv').open())):
            S = np.asarray(st[i, :L[i]], np.float64)
            for side in 'LR':
                c = closes(S, side)
                yield sp, e['episode'], side, len(S), c


# ---------------------------------------------------------------- no model
def metrics(*_):
    rows = []
    for n in MODELS:
        f = PA / f'out/{n}_rollout.csv'
        if not f.is_file(): continue
        d = pd.read_csv(f); d = d[d.config.isin(['plain', 'tokens'])].assign(back_ok=lambda x: x.back >= .3, nearer=lambda x: x.err1 < x.err0 - 2)
        p = d[d['mode'] == 'miss'].merge(d[d['mode'] == 'ctrl'], on=['run', 'side'], suffixes=('_m', '_c'))
        r = d[d['mode'] == 'real']
        rows.append(dict(model=n, real_back=f"{r.back_ok.sum()}/{len(r)}", real_back_nearer=f"{(r.back_ok & r.nearer).sum()}/{len(r)}",
                         real_err_px=f"{r.err0.median():.1f}->{r.err1.median():.1f}",
                         miss_back=f"{p.back_ok_m.sum()}/{len(p)}", firm_back=f"{p.back_ok_c.sum()}/{len(p)}", firm_open=f"{(p.open_c >= 0).sum()}/{len(p)}",
                         only_after_miss=int((p.back_ok_m & ~p.back_ok_c).sum()), only_after_firm=int((~p.back_ok_m & p.back_ok_c).sum()),
                         discrimination=round(p.back_ok_m.mean() - p.back_ok_c.mean(), 2),
                         back_size_miss_minus_firm=round(float(np.nanmedian(p.back_m.fillna(0) - p.back_c.fillna(0))), 2)))
    t = pd.DataFrame(rows); t.to_csv(OUT / 'metrics.csv', index=False); print(t.to_string(index=False))
    print('discrimination = P(back >= 0.3 | synthetic miss) - P(back >= 0.3 | same scene, firm grasp); the two differ only in the touch of that hand after the close')


def data(*_):
    rows, steps = [], {}
    for sp, ep, side, T, c in demo_regrasps():
        steps[sp] = steps.get(sp, 0) + (T if side == 'L' else 0)
        if not c: continue
        first = c[0][2]
        for j in range(len(c) - 1):
            k, o, lab = c[j]; nx = c[j + 1][0]
            if lab in ('empty', 'none', 'light'):
                rows.append(dict(split=sp, ep=ep[-30:], side=side, first_label=first, which=j + 1, label=lab, close=k, reopen=o, next_close=nx, open_steps=nx - o, next_label=c[j + 1][2]))
    d = pd.DataFrame(rows); d.to_csv(OUT / 'data_regrasps.csv', index=False)
    print('steps per split', steps); print(d.to_string(index=False))
    for sp, g in d.groupby('split'):
        print(f"{sp}: {g.ep.nunique()} episodes with a non-grasp close followed by another close, {len(g)} such closes, {g.open_steps.sum()} steps open before the next close = {g.open_steps.sum() / steps[sp]:.2%} of the steps; per hand {g.side.value_counts().to_dict()}")
    print('(a policy sample is a 50-step chunk: chunks that START in these open phases are the re-aim examples; their share is about the share of steps)')


# ---------------------------------------------------------------- with a policy
def policy(tag):
    from evaluate import Policy
    from replay import CKPT
    return Policy(CKPT if tag == 'off' else Path(tag).resolve())


def episode(sp, name, cache={}):
    from progress_tokens import DATA
    from regrasp_reach_eval import demo_episodes
    if sp not in cache: cache[sp] = {e['name']: e for e in demo_episodes(DATA, sp)}
    return cache[sp][name]


def plan(p, S, imgs, ts):
    return p(np.asarray(S)[ts].astype(np.float32), [imgs(int(t)) for t in ts], None if p.enc is None else np.zeros((len(ts), 2 * 18), np.float32))


def regrasp(p, name):
    from evaluate import pixel
    rows = []
    for sp, ep, side, T, c in demo_regrasps():
        if not c: continue
        e = episode(sp, ep); S = e['S'].astype(np.float64); a = ARM[side]
        segs = []
        k0 = c[0][0]; segs.append(('reach before first close', np.arange(max(0, k0 - 40), k0 - 20, 4)))
        for j in range(len(c) - 1):
            k, o, lab = c[j]; nx = c[j + 1][0]
            if lab in ('empty', 'none', 'light') and nx - o > 6: segs.append(('open after empty close', np.arange(o, max(o + 1, nx - 5), 2)))
        if len(segs) == 1 and sp != 'train' and np.random.default_rng(len(ep)).random() > .3: continue      # keep all re-aim episodes, a share of the others
        if len(segs) == 1 and sp == 'train' and np.random.default_rng(len(ep)).random() > .15: continue
        for kind, ts in segs:
            ts = ts[ts + 20 < len(S)]
            if not len(ts): continue
            ch = plan(p, S, e['img'], ts)
            for j, t in enumerate(ts):
                act, pl = S[t + 20, a] - S[t, a], ch[j, 19, a] - S[t, a]; pa, pp = pixel(side, S[t + 20, a]) - pixel(side, S[t, a]), pixel(side, ch[j, 19, a]) - pixel(side, S[t, a])
                rows.append(dict(model=name, split=sp, ep=ep[-30:], side=side, kind=kind, t=t, err_deg=np.rad2deg(np.abs(ch[j, :20, a] - S[t + 1:t + 21, a]).mean()),
                                 actual_deg=np.rad2deg(rms(act)), planned_deg=np.rad2deg(rms(pl)), cos=float(act @ pl / (np.linalg.norm(act) * np.linalg.norm(pl) + 1e-9)),
                                 gain=float(act @ pl / (act @ act + 1e-12)), px_actual=np.hypot(*pa), px_cos=float(pa @ pp / (np.linalg.norm(pa) * np.linalg.norm(pp) + 1e-9)),
                                 opens_ok=float((ch[j, :15, WIDTH[side]].max() > .035) == (S[t + 1:t + 16, WIDTH[side]].max() > .035))))
    d = pd.DataFrame(rows); d.to_csv(OUT / f'{name}_regrasp.csv', index=False, float_format='%.4g')
    d['held_out'] = np.where(d.split == 'train', 'train', 'held-out')
    m = d[d.actual_deg > .5]          # direction only where the arm really moves
    t = d.groupby(['kind', 'held_out']).agg(frames=('t', 'size'), episodes=('ep', 'nunique'), err_deg=('err_deg', 'mean'), actual_deg=('actual_deg', 'mean'), planned_deg=('planned_deg', 'mean'), gripper_ok=('opens_ok', 'mean'))
    t = t.join(m.groupby(['kind', 'held_out']).agg(moving=('t', 'size'), cos=('cos', 'median'), gain=('gain', 'median'), px_cos=('px_cos', 'median')))
    print(t.round(2).to_string())


def hs_hook(p):
    store = {}
    h = p.model.model.action_head.register_forward_hook(lambda m, i, o: store.setdefault('hs', []).append(i[0].mean(1).float().cpu().numpy()))
    return store, h


@torch.inference_mode()
def image_feat(p, imgs):
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
    maps, _ = p.backbone(p.model.image_input(x)[:, 0]); f = p.model.model.input_proj(maps[0]).flatten(2)
    return torch.cat([f.mean(2), f.amax(2)], 1).float().cpu().numpy()


def close_samples():
    """First closes: (src, episode, side, close, label, S, img) from demos (all splits) and the real OFF16K runs (analysis/empty_regrasp/closes.csv)."""
    from regrasp_reach_eval import real_episodes
    for sp, ep, side, T, c in demo_regrasps():
        if c and c[0][2] in ('empty', 'grasp') and c[0][0] + 15 < T:
            e = episode(sp, ep); yield 'demo_' + sp, ep, side, c[0][0], c[0][2], e['S'], e['img']
    d = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=['']); d = d[(d.n == 1) & d.label.isin(['empty', 'grasp'])]
    for run, g in d.groupby('run'):
        e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')), None)
        if e is None: continue
        for r in g.itertuples():
            if r.close + 15 < len(e['S']): yield 'real', f'eval_{run}', r.side, int(r.close), r.label, e['S'], e['img']


def probe(p, name):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score, r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from evaluate import PX, grasp_offset, pixel
    goal = grasp_offset(); store, hook = hs_hook(p); rows, X_img, X_hs = [], [], []
    for src, ep, side, k, lab, S, img in close_samples():
        g = PA / 'feat' / f"{src}__{ep}.npz"
        if not g.is_file(): continue
        geom = np.load(g)['geom']; ts = np.arange(k + 3, k + 13, 3); store.clear()
        ch = plan(p, S, img, ts); X_hs.append(np.concatenate(store['hs'])); X_img.append(image_feat(p, [img(int(t)) for t in ts]))
        off = geom[k, 4 + 2 * H[side]:6 + 2 * H[side]] * PX - goal[side]; a = ARM[side]
        for j, t in enumerate(ts):
            mv = pixel(side, ch[j, 29, a]) - pixel(side, S[t, a]); back = (ch[j, :30, a] - S[k, a]) @ (S[k - 15, a] - S[k, a]) / ((S[k - 15, a] - S[k, a]) @ (S[k - 15, a] - S[k, a]) + 1e-12)
            rows.append(dict(model=name, src=src, ep=ep, side=side, label=lab, t=t - k, off_x=off[0], off_y=off[1], plan_px_x=mv[0], plan_px_y=mv[1], plan_back=float(back.max()), plan_open=float(ch[j, :15, WIDTH[side]].max() > .035)))
    hook.remove(); d = pd.DataFrame(rows); Xi, Xh = np.concatenate(X_img), np.concatenate(X_hs); d.to_csv(OUT / f'{name}_probe.csv', index=False, float_format='%.4g')
    grp = (d.src.str.startswith('demo').map({True: 'd', False: 'r'}) + d.ep).to_numpy(); y = (d.label == 'empty').to_numpy(); cv = GroupKFold(5)
    print(f"samples {len(d)}: " + ', '.join(f'{s} {l} {n}' for (s, l), n in d.groupby([d.src.str[:4], 'label']).size().items()))
    def cvpred(model, X, t, g):
        out = np.zeros(len(t), float)
        for tr, te in cv.split(X, t, g):
            m = model().fit(X[tr], t[tr]); out[te] = m.predict_proba(X[te])[:, 1] if hasattr(m, 'predict_proba') else m.predict(X[te])
        return out
    res = {}
    for fn, X in (('image features', Xi), ('decoder output', Xh)):
        for side in 'LR':
            s = (d.side == side).to_numpy()
            pe = cvpred(lambda: make_pipeline(StandardScaler(), PCA(32), LogisticRegression(C=.1, max_iter=2000)), X[s], y[s], grp[s])
            em = s & y; r2 = []
            for c in ('off_x', 'off_y'):
                q = cvpred(lambda: make_pipeline(StandardScaler(), PCA(32), Ridge(10.)), X[s], d[c].to_numpy()[s], grp[s]); r2.append(r2_score(d[c][s], q))
            res[(fn, side)] = dict(auc_empty_vs_firm=roc_auc_score(y[s], pe), r2_offset_x=r2[0], r2_offset_y=r2[1])
    t = pd.DataFrame(res).T; print(t.round(2).to_string())
    print('the plan itself, empty closes only: does the planned move (3 s, px) point against the offset (re-aim)?')
    for (side, src), g in d[d.label == 'empty'].groupby(['side', d.src.str[:4]]):
        if len(g) < 6: continue
        print(f"  {side} {src} n={len(g)}: corr(plan x, -offset x) {np.corrcoef(g.plan_px_x, -g.off_x)[0, 1]:+.2f}, corr(plan y, -offset y) {np.corrcoef(g.plan_px_y, -g.off_y)[0, 1]:+.2f}; plan opens {g.plan_open.mean():.2f}, back {g.plan_back.median():.2f}")
    for (side, lab), g in d.groupby(['side', 'label']): print(f'  {side} {lab}: plan opens {g.plan_open.mean():.2f}, back median {g.plan_back.median():.2f}, n={len(g)}')


def swap(p, name):
    """Real first closes of the same hand: the touch (relative to each run's first frames) or the camera image of one condition put into the other."""
    S_all = [s for s in close_samples() if s[0] == 'real']; rng = np.random.default_rng(0); rows = []
    for side in 'LR':
        E = [s for s in S_all if s[2] == side]; by = {l: [s for s in E if s[4] == l] for l in ('empty', 'grasp')}
        if not by['empty'] or not by['grasp']: continue
        for src, ep, _, k, lab, S, img in E:
            other = by['grasp' if lab == 'empty' else 'empty']; a = ARM[side]; t = k + 6
            near = min(other, key=lambda o: rms(o[5][o[3] + 6, a] - S[t, a])); pick = other[rng.integers(len(other))]
            base = S[t].astype(np.float64); variants = {'recorded': (base, img(t))}
            x = base.copy(); o = pick[5]; x[TAC[side]] = o[pick[3] + 6, TAC[side]] - o[:5, TAC[side]].mean(0) + S[:5, TAC[side]].mean(0); variants['touch of the other'] = (x, img(t))
            variants['image of the other'] = (base, near[6](near[3] + 6))
            ch = p(np.stack([v[0] for v in variants.values()]).astype(np.float32), [v[1] for v in variants.values()], None if p.enc is None else np.zeros((len(variants), 36), np.float32))
            to = S[k - 15, a] - S[k, a]
            for j, v in enumerate(variants):
                op = np.flatnonzero(ch[j, :15, WIDTH[side]] > .035)
                rows.append(dict(model=name, run=ep, side=side, label=lab, variant=v, opens=float(len(op) > 0), back=float(((ch[j, op[0]:, a] - S[k, a]) @ to / (to @ to + 1e-12)).max()) if len(op) else np.nan))
    d = pd.DataFrame(rows); d.to_csv(OUT / f'{name}_swap.csv', index=False, float_format='%.4g')
    print(d.groupby(['side', 'label', 'variant'], sort=False).agg(n=('run', 'size'), opens=('opens', 'mean'), back_if_open=('back', 'median'), back_ge_03=('back', lambda x: (x >= .3).sum() / len(x))).round(2).to_string())
    print('back = largest planned move toward the pose 1.5 s before the close (1 = all the way) AFTER the planned opening, one plan 0.6 s after the close; back_ge_03 = share of all plans that open and move back >= 0.3')


if __name__ == '__main__':
    torch.set_num_threads(3); OUT.mkdir(exist_ok=True); mode = sys.argv[1]
    if mode in ('metrics', 'data'): globals()[mode]()
    else: globals()[mode](policy(sys.argv[2]), sys.argv[3])
    print(mode, 'peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
