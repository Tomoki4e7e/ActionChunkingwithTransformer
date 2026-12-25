"""Offline evaluation of the token policy against OFF16K (no robot, nothing trained here).
  rollout <tag>   pseudo closed loop of analysis/miss_regrasp_eval/rollout.py (same scenes, same assumptions: perfect tracking, image frozen at the close)
                  configs of the token policy: tokens (as trained), hidden (all tokens hidden), rewind (surprise -> older plans dropped and progress set back 3 s, for 3 s)
  inject <tag>    recorded frames, only the surprise (or progress) channels are changed: does the plan react to the token itself?
  demos <tag>     error of the plan against the demonstrations of the eval + test splits, by phase
  reach <tag>     right-arm reach after a firm left grasp (src/reach_set_eval.py scenes)
tag: off | <checkpoint path> [name]  -> out/<name>_<mode>.csv"""
import resource, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/slip_diagnosis'), str(ROOT / 'analysis/miss_regrasp_eval')]
sys.path.insert(0, str(ROOT / 'analysis/miss_regrasp_eval'))
from analyze import ARM, COL, events
import rollout as R
import rt_control_ACT_xela as live
from attention_eval import load_policy
from progress_tokens import BACK, DATA, DIM, GROUPS, LAG, MOD, WORK, ImageReader, contact, features, load_encoder
from regrasp_reach_eval import RIGHT_ARM, demo_episodes, real_episodes
from replay import CKPT
from tactile_empty_pattern import checkpoint_pattern
W, TOKEN = 100, 2 * DIM
P_ = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')


FIT = dict(np.load(DATA / 'scene_shift_fit.npz')); SIDE = {'L': 'left', 'R': 'right'}
PX = np.array([32., 24.])      # geometry units -> px


def pixel(side, pose): return FIT[f'J_{SIDE[side]}'] @ pose + FIT[f'b_{SIDE[side]}']


def grasp_offset():
    """Opening - gripper (px, read from the image) at the closes of the train demos: median per hand = where a grasp should be."""
    out = {'L': [], 'R': []}
    for f in sorted((WORK / 'feat').glob('demo_train__*.npz')):
        z = np.load(f); w = z['joint']
        for h, side in enumerate('LR'):
            c = np.flatnonzero(w[:, 7 + 9 * h] < .010)
            if len(c): out[side].append(z['geom'][c[0], 4 + 2 * h:6 + 2 * h] * PX)
    return {k: np.median(v, 0) for k, v in out.items()}


class Policy:
    def __init__(self, ckpt):
        self.model, self.config, _ = load_policy(Path(ckpt), 'cuda', state_transform=True)
        self.pattern = checkpoint_pattern(Path(ckpt).parent, self.config)
        self.stats = {k: v.astype(np.float32) for k, v in np.load(Path(ckpt).with_name('dataset_stats.npz')).items() if k != 'example_qpos'}
        self.enc = load_encoder(Path(ckpt).parent / 'residual_tactile') if self.config.get('residual_tactile_dim') else None
        self.backbone = self.model.model.backbones[0]
        info = torch.load(Path(ckpt).parent / 'residual_tactile/nets.pt', weights_only=False) if self.enc else {}
        self.feat = WORK / info.get('feat', 'feat')        # image features of the frozen policy the token networks were fitted on
        self.source = None if info.get('ckpt', 'OFF16K') == 'OFF16K' else info['ckpt']

    def qpos(self, states, tokens):
        q = (self.pattern.apply(np.asarray(states, np.float64)).astype(np.float32) - self.stats['qpos_mean']) / self.stats['qpos_std']
        return torch.as_tensor(q if self.enc is None else np.concatenate([q, tokens], 1), dtype=torch.float32, device='cuda')

    @torch.inference_mode()
    def __call__(self, states, images, tokens=None):
        """-> chunks (T, 50, 18) in rad / m."""
        out = []
        for a in range(0, len(states), 64):
            x = torch.from_numpy(np.stack(images[a:a + 64])).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
            out.append(self.model(self.qpos(states[a:a + 64], None if tokens is None else tokens[a:a + 64]), x)[..., :18].cpu().numpy())
        return np.concatenate(out) * self.stats['action_std'][:18] + self.stats['action_mean'][:18]


class History:
    """Token inputs of rollouts: recorded features up to the close, then the simulated ones (image and geometry frozen)."""
    def __init__(self, S, feat, c):
        self.base, self.torque0 = S[:5].mean(0), S[:5, 18:36].mean(0)
        self.rows = {k: [feat[k][t].astype(np.float32) for t in range(max(0, c - 60), c)] for k in MOD}
        self.image = feat['image'][c].astype(np.float32)

    def push(self, x):
        t = []
        for tac, side in ((slice(126, 216), 'left'), (slice(36, 126), 'right')):
            d = x[tac] - self.base[tac]; t.append(d - (d @ P_[f'{side}_u']) * P_[f'{side}_u'])
        for k, v in zip(MOD, (self.image, x[:18], x[18:36] - self.torque0, np.concatenate(t) / 1000)): self.rows[k].append(np.asarray(v, np.float32))

    def at(self, d): return {k: v[max(0, len(v) - 1 - d)] for k, v in self.rows.items()}


def tokens_of(enc, hist):
    get = lambda d: {k: torch.as_tensor(np.stack([h.at(d)[k] for h in hist]), device='cuda') for k in MOD}
    tok, z = enc.tokens(enc.pair(get(0), get(BACK), get(LAG)))
    return tok.cpu().numpy(), z.cpu().numpy()


def rollout(p, name):
    todo, rows, start = R.scenes(), [], time.time()
    goal = grasp_offset(); print('offset at a grasp in the demos (px)', {k: v.round(1).tolist() for k, v in goal.items()})
    configs = ['plain'] if p.enc is None else ['tokens', 'hidden', 'rewind']
    th = np.nan if p.enc is None else threshold(p)
    amean, astd = p.stats['action_mean'][:18], p.stats['action_std'][:18]
    print('surprise threshold of the rewind (95 % of the train demos never cross it for 0.6 s)', th)
    for a in range(0, len(todo), 8):
        data = []
        with ThreadPoolExecutor(4) as pool:
            for run, side, c, mode in todo[a:a + 8]:
                e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); ts = range(max(0, c - 49), c + 1)
                data.append(dict(run=run, side=side, c=c, mode=mode, S=e['S'].astype(np.float64), ts=ts, img=list(pool.map(e['img'], ts)), feat=dict(np.load(p.feat / f"real__eval_{run}.npz")), geom=np.load(WORK / 'feat' / f"real__eval_{run}.npz")['geom']))
        net, rolls = p.model.model, []
        for i, d in enumerate(data):
            S, c = d['S'], d['c']; tok = None if p.enc is None else p.enc(d['feat'])[0]
            pre = {q: p(S[d['ts'].start:c].astype(np.float32), d['img'][:-1], None if tok is None else tok[d['ts'].start:c] * (q != 'hidden')) for q in {('hidden' if q == 'hidden' else 'on') for q in configs}}
            x = S[c].copy(); x[18:36] = S[c - 10:c, 18:36].mean(0); o = R.TAC['R' if d['side'] == 'L' else 'L']; x[o] = S[c - 1, o]
            for q in configs:
                pol = R.make_policy(1., 10)
                for k, chunk in enumerate(pre['hidden' if q == 'hidden' else 'on']): R.step(pol, chunk, S[d['ts'].start + k])
                rolls.append(dict(d=d, i=i, q=q, pol=pol, grip=live.BinaryGrippers(), x=x.copy(), hist=History(S, d['feat'], c), high=0, back=-1, tok=[] if tok is None else list(tok[max(0, c - 40):c]), cmd=[], g=[], z=[]))
        frozen = torch.stack([torch.from_numpy(np.ascontiguousarray(d['img'][-1])).permute(2, 0, 1).float().div(255) for d in data]).cuda()
        with torch.inference_mode():
            fixed = R.Fixed(); f, pos = p.backbone(p.model.image_input(frozen[:, None])[:, 0]); fixed.features, fixed.pos = f[0], pos[0]; net.backbones[0] = fixed; fixed.index = torch.tensor([r['i'] for r in rolls]).cuda(); dummy = torch.zeros(len(rolls), 1, 3, 240, 320, device='cuda')
            for k in range(W):
                for r in rolls: r['x'][R.TAC[r['d']['side']]] = R.tactile(r['d']['S'], r['d']['side'], r['d']['c'], r['d']['mode'], k, r['x'][R.WIDTH[r['d']['side']]] < .010); r['hist'].push(r['x'])
                tok = None
                if p.enc is not None:
                    tok, z = tokens_of(p.enc, [r['hist'] for r in rolls])
                    for n, r in enumerate(rolls):
                        r['tok'].append(tok[n].copy()); r['z'].append(z[n])
                        if r['q'] == 'hidden': tok[n] = 0
                        if r['q'] == 'rewind':
                            hand = COL[r['d']['side']]; r['high'] = r['high'] + 1 if z[n][hand] > th else 0
                            if r['high'] >= 6 and k > r['back']: r['back'] = k + 30; r['pol'].gripper_from[R.WIDTH[r['d']['side']]] = (r['pol'].time, r['pol'].time, -1); r['old'] = r['tok'][-31]
                            if k <= r['back']:
                                for h in (0, 1): ch = np.array(GROUPS['progress']) + h * DIM; tok[n][ch] = r['old'][ch]
                chunk = net(p.qpos(np.stack([r['x'] for r in rolls]), tok), dummy, None)[0][..., :18].cpu().numpy() * astd + amean
                for n, r in enumerate(rolls):
                    cmd = R.step(r['pol'], chunk[n], r['x']); out, _ = r['grip'].apply(cmd, r['x']); r['cmd'].append(cmd); r['g'].append(out[[7, 16]]); r['x'][:18] = out; r['x'][[8, 17]] = out[[7, 16]] / 2
        net.backbones[0] = p.backbone
        for r in rolls:
            d, side = r['d'], r['d']['side']; S, c, s = d['S'], d['c'], ARM[side]; cmd, g = np.stack(r['cmd']), np.stack(r['g']); ev = events(g[:, COL[side]], cmd[:, s], S[c, s], S[c - 15, s]); o = 'R' if side == 'L' else 'L'; far = [events(g[:, COL[side]], cmd[:, s], S[c, s], S[max(0, c - n), s])['back'] for n in (30,)]
            miss = d['geom'][c, 4 + 2 * COL[side]:6 + 2 * COL[side]] * PX - goal[side]; end = cmd[ev['reclose'], s] if ev['reclose'] >= 0 else cmd[-1, s]; moved = pixel(side, end) - pixel(side, S[c, s])
            rows.append(dict(policy=name, off_x=miss[0], off_y=miss[1], move_x=moved[0], move_y=moved[1], err0=np.hypot(*miss), err1=np.hypot(*(miss - moved)), config=r['q'], run=d['run'], side=side, mode=d['mode'], **ev, back3=far[0], z_max=float(np.max(np.stack(r['z'])[:30, COL[side]])) if r['z'] else np.nan, other_travel=np.rad2deg(np.sqrt(((cmd[-1, ARM[o]] - S[c, ARM[o]]) ** 2).mean())), jump=np.rad2deg(np.abs(np.diff(cmd[:, s], axis=0)).max()), rewinds=int(r['back'] >= 0)))
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/{name}_rollout.csv', index=False, float_format='%.4g')
    t = d.assign(opened=d.open >= 0, reclosed=d.reclose >= 0, back_ok=d.back >= .3, nearer=d.err1 < d.err0 - 2).groupby(['config', 'mode', 'side']).agg(n=('run', 'size'), opened=('opened', 'sum'), back_ok=('back_ok', 'sum'), back=('back', 'median'), excursion=('excursion', 'median'), reclosed=('reclosed', 'sum'), shift=('shift', 'median'), success=('success', 'sum'), t_open=('open', 'median'), other_travel=('other_travel', 'median'), jump=('jump', 'max'), rewinds=('rewinds', 'sum'), err_px_at_miss=('err0', 'median'), err_px_reclose=('err1', 'median'), closer=('nearer', 'sum'))
    print(t.round(2).to_string()); print(round(time.time() - start), 's')


def threshold(p):
    folds = torch.load(Path(p.config['ckpt_dir']) / 'residual_tactile/nets.pt', weights_only=False)['folds']; run = lambda x: np.min(np.lib.stride_tricks.sliding_window_view(x, 6), 1).max()
    return float(np.quantile([max(run(z[:, h]) for h in (0, 1)) for k, f in folds.items() for z in [p.enc(dict(np.load(p.feat / f'{k}.npz')), f)[1]]], .95))


def demo_set(p, splits=('test', 'eval')):
    sys.path.insert(0, str(ROOT / 'analysis/progress_encoder')); from segment import holds
    for sp in splits:
        for e in demo_episodes(DATA, sp):
            f = dict(np.load(p.feat / f"{e['src']}__{e['name']}.npz")); yield e, f, holds(dict(joint=f['joint'], touch=f['touch'].astype(np.float32), t=np.arange(len(f['joint']))))


def demos(p, name):
    rows = []
    for e, f, h in demo_set(p):
        S = e['S']; ts = np.arange(0, len(S) - 15, 5); c = p(S[ts], [e['img'](int(t)) for t in ts], None if p.enc is None else p.enc(f)[0][ts]); n = h[ts].sum(1)
        for j, t in enumerate(ts):
            m = min(30, len(S) - 1 - t); err = np.abs(c[j, :m] - S[t + 1:t + 1 + m, :18]); rows.append(dict(policy=name, split=e['src'], ep=e['name'], t=t, hands=n[j], arm_deg=np.rad2deg(err[:, [*range(7), *range(9, 16)]].mean()), grip_wrong=float(((c[j, :m][:, [7, 16]] < .025) != (S[t + 1:t + 1 + m][:, [7, 16]] < .025)).mean())))
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/{name}_demos.csv', index=False, float_format='%.4g'); print(d.groupby(['split', 'hands'])[['arm_deg', 'grip_wrong']].agg(['mean', 'size']).round(3).to_string())


def inject(p, name):
    """One-frame plans. `like a miss`: surprise 9 sigma, expected touch of a firm grasp, observed none. `as expected`: observed = expected."""
    S_, F_, rows = list(GROUPS['surprise']), list(GROUPS['progress']), []
    def miss(t, h): t = t.copy(); t[:, h * DIM] = np.arcsinh(9.); t[:, h * DIM + 1] = 1.4; t[:, h * DIM + 2] = -1.1; return t
    def calm(t, h): t = t.copy(); t[:, h * DIM] = 0; t[:, h * DIM + 2] = t[:, h * DIM + 1]; return t
    def late(t, h, src): t = t.copy(); ch = np.r_[np.array(F_), np.array(F_) + DIM]; t[:, ch] = src[ch]; return t
    def add(kind, ep, h, S, img, tok, ts, src):
        if not len(ts): return
        im = [img(int(t)) for t in ts]; ref = p(S[ts], im, tok[ts]); s = slice(9 * h, 9 * h + 7)
        for v, t2 in (('recorded', tok[ts]), ('like a miss', miss(tok[ts], h)), ('as expected', calm(tok[ts], h)), ('progress 3 s earlier', late(tok[ts], h, src)), ('miss + progress earlier', late(miss(tok[ts], h), h, src)), ('all hidden', tok[ts] * 0)):
            c = ref if v == 'recorded' else p(S[ts], im, t2); go = ref[:, 20, s] - ref[:, 0, s]
            rows.append(dict(policy=name, kind=kind, ep=ep, hand='LR'[h], change=v, opens=float((c[:, :15, 7 + 9 * h].max(1) > .035).mean()), arm_change_deg=float(np.rad2deg(np.sqrt(((c[:, :20, s] - ref[:, :20, s]) ** 2).mean())))))
    for e, f, hold in demo_set(p):
        tok = p.enc(f)[0]
        for h in (0, 1):
            on = np.flatnonzero(hold[:, h]); two = np.flatnonzero(hold.all(1))
            if len(on) > 30: q = on[0]; add('demo, just grasped', e['name'], h, e['S'], e['img'], tok, np.arange(q + 5, min(q + 21, len(tok)), 5), tok[max(0, q - 25)])
            if len(two) > 30: add('demo, dressing', e['name'], h, e['S'], e['img'], tok, two[10:-10:15], tok[max(0, two[0] - 25)])
    for run, side, c, mode in R.scenes():
        if mode != 'real': continue
        e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); tok = p.enc(dict(np.load(p.feat / f'real__eval_{run}.npz')))[0]; add('robot, real miss', run, COL[side], e['S'], e['img'], tok, np.arange(c + 6, c + 16, 3), tok[max(0, c - 30)])
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/{name}_inject.csv', index=False, float_format='%.4g'); print(d.groupby(['kind', 'hand', 'change'], sort=False)[['opens', 'arm_change_deg']].agg({'opens': ['size', 'mean'], 'arm_change_deg': 'median'}).round(2).to_string())


def reach(p, name):
    import argparse, reach_set_eval as RS
    a = argparse.Namespace(dataset_dir=str(DATA), real=['output/online/eval_*cm_*'], since='2026-12-15', pattern='log/tactile_empty_pattern/both.npz'); scenes, proj = RS.collect(a); scenes = [s for s in scenes if s['scene'] == 'firm']; reader = None; rows = []
    for s in scenes:
        tok = None
        if p.enc is not None:
            f = p.feat / f"{s['src']}__{s['name']}.npz"
            if f.is_file(): f = dict(np.load(f))
            else:
                reader = reader or ImageReader(p.source); last = s['ts'][-1] + 1; parts = [reader([np.array(s['img'](t)) for t in range(b, min(b + 64, last))]) for b in range(0, last, 64)]; f = features(s['S'][:last], *(np.concatenate(q) for q in zip(*parts)))
            tok = p.enc(f)[0][s['ts']]
        c = p(np.stack([s['S'][t] for t in s['ts']]), [s['img'](t) for t in s['ts']], tok); near = c[np.arange(len(c)), c[..., 16].argmin(1)][:, RIGHT_ARM]; rows.append(dict(policy=name, src=s['src'], name=s['name'], pos=s['pos'], score=float(np.median(proj(np.rad2deg(near)))), L_reopen=float((c[..., 7].max(1) > .035).mean())))
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/{name}_reach.csv', index=False, float_format='%.4g')
    for src, g in d.groupby('src'): print(src, len(g), 'gain %.2f [%.2f, %.2f]' % RS.bootstrap_gain(g.pos, g.score), 'left reopens %.1f %%' % (100 * g.L_reopen.mean()), g.groupby('pos').score.mean().round(2).to_dict())


if __name__ == '__main__':
    torch.set_num_threads(3); (HERE / 'out').mkdir(exist_ok=True); mode, tag = sys.argv[1:3]; ck = CKPT if tag == 'off' else Path(tag).resolve(); name = 'off' if tag == 'off' else sys.argv[3]
    globals()[mode](Policy(ck), name); print(mode, name, 'peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
