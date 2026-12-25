"""Offline evaluation of ⑪ (src/goal_act.py) and of the RETURN step, against ④ (and ⑨⑩ as the upper bound). No robot, no training.
  rollout <ckpt> <name>   torque-corrected closed loop of analysis/progress_act/evaluate.py (same scenes; image frozen at the close,
                          perfect tracking, recorded torque of the run), two configs:
                            plain   the policy as it is
                            return  after a detected miss the arm goes back along its own recent path to the pre-grasp pose, the
                                    hand open, the temporal ensemble is cleared, then the policy continues (evaluation-time only)
                          -> analysis/progress_act/out/<name>_goalret_rollout.csv
  demos | reach <ckpt> <name>      evaluate.py modes (arm error on unseen demos by phase, right-arm following)
  regrasp <ckpt> <name>            diagnose.py regrasp (plan direction after an empty close in the demos)
  swap <ckpt> <name>               goal-swap test on held-out demo frames (⑪ only): the predicted goal of the hand is replaced by the one of
                                   a frame of another demo; does the arm plan follow the given goal?
Miss detection of RETURN (same for every policy, no gripper timing): the touch surprise of ⑤'s residual-tactile encoder (log/sock_v4/
off_nogeom_noattn_surprise_progress_drop03_tacdrop03/.../residual_tactile, fitted on ④'s features) above its threshold 4.3968 for 6
consecutive steps (0.6 s). The threshold is ⑤'s rewind threshold: the 95 % quantile over the training demos (out-of-fold) of the largest
0.6 s run of the surprise, i.e. 95 % of the training demos never trigger it. Recomputed and printed here.
Pre-grasp pose = the recorded arm pose 1.5 s before the close (the reference of the back-off metric), reached by retracing the path."""
import os, resource, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch, yaml
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'analysis/progress_act'), str(ROOT / 'analysis/reaim_diagnosis'), str(ROOT / 'src'), str(HERE)]
import evaluate as E
from evaluate import R, live, ARM, COL, events, PX, pixel, grasp_offset, real_episodes, WORK, W, History, tokens_of, load_encoder
M5 = ROOT / 'log/sock_v4/off_nogeom_noattn_surprise_progress_drop03_tacdrop03/20261222_0602_56'
TH5, RUN, BEFORE = 4.396837, 6, 15
LIMIT = int(os.environ['SMOKE_LIMIT']) if os.environ.get('SMOKE_LIMIT') else None      # smoke tests only
plain_load = E.load_policy


def load_policy(ckpt, device, state_transform=False):
    """evaluate.Policy loader: a ⑪ checkpoint (goal_heads.pt beside it) becomes the goal-conditioned policy, anything else as before."""
    ckpt = Path(ckpt)
    if not (ckpt.parent / 'goal_heads.pt').is_file():
        return plain_load(ckpt, device, state_transform)
    import goal_act as G
    config = yaml.safe_load(ckpt.with_name('config.yaml').read_text())
    os.environ['GOAL_HEADS'] = str(ckpt.parent / 'goal_heads.pt')
    model = G.make_goal_policy(dict(config, device=device, pretrained_backbone=False, ckpt_dir=None))
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True)); model.to(device).eval()
    with np.load(ckpt.with_name('dataset_stats.npz')) as s:
        norm = {k: torch.as_tensor(s[k], dtype=torch.float32, device=device) for k in ('qpos_mean', 'qpos_std')}
        with np.load(Path(torch.load(os.environ['GOAL_HEADS'], weights_only=False)['src_ckpt']).with_name('dataset_stats.npz')) as s4:
            assert all(np.array_equal(s[k], s4[k]) for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')), 'normalization differs from ④'
    return model, config, norm


E.load_policy = load_policy


def surprise():
    info = torch.load(M5 / 'residual_tactile/nets.pt', weights_only=False); enc = load_encoder(M5 / 'residual_tactile'); feat = WORK / info.get('feat', 'feat')
    th = E.threshold(SimpleNamespace(config={'ckpt_dir': str(M5)}, enc=enc, feat=feat))
    print(f'RETURN miss detection: ⑤ surprise > {th:.4f} for {RUN} steps (expected {TH5})'); assert abs(th - TH5) < 1e-3
    return enc, feat, th


def rollout(p, name):
    enc, feat5, th = surprise(); todo, rows, start = R.scenes()[:LIMIT], [], time.time(); goal = grasp_offset()
    amean, astd = p.stats['action_mean'][:18], p.stats['action_std'][:18]; configs = ['plain', 'return']
    net = p.model.model; has_goal = hasattr(net, '_goal')
    for a in range(0, len(todo), 8):
        data = []
        with ThreadPoolExecutor(4) as pool:
            for run, side, c, mode in todo[a:a + 8]:
                e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); ts = range(max(0, c - 49), c + 1)
                data.append(dict(run=run, side=side, c=c, mode=mode, S=e['S'].astype(np.float64), ts=ts, img=list(pool.map(e['img'], ts)),
                                 feat=dict(np.load(feat5 / f'real__eval_{run}.npz')), geom=np.load(WORK / 'feat' / f'real__eval_{run}.npz')['geom']))
        rolls = []
        for i, d in enumerate(data):
            S, c = d['S'], d['c']; pre = p(S[d['ts'].start:c].astype(np.float32), d['img'][:-1], None)
            x = S[c].copy(); o = R.TAC['R' if d['side'] == 'L' else 'L']; x[o] = S[c - 1, o]
            for q in configs:
                pol = R.make_policy(1., 10)
                for k, chunk in enumerate(pre): R.step(pol, chunk, S[d['ts'].start + k])
                rolls.append(dict(d=d, i=i, q=q, pol=pol, grip=live.BinaryGrippers(), x=x.copy(), hist=History(S, d['feat'], c), high=0, trigger=-1, path=None, cmd=[], g=[], z=[]))
        frozen = torch.stack([torch.from_numpy(np.ascontiguousarray(d['img'][-1])).permute(2, 0, 1).float().div(255) for d in data]).cuda()
        with torch.inference_mode():
            fixed = R.Fixed(); f, pos = p.backbone(p.model.image_input(frozen[:, None])[:, 0]); fixed.features, fixed.pos = f[0], pos[0]
            net.backbones[0] = fixed; fixed.index = torch.tensor([r['i'] for r in rolls]).cuda(); dummy = torch.zeros(len(rolls), 1, 3, 240, 320, device='cuda')
            if has_goal:
                net._goal_img = net._goal.image(p.model.image_input(frozen[:, None])[:, 0])[fixed.index]
            for k in range(W):
                for r in rolls:
                    d = r['d']; r['x'][18:36] = d['S'][min(d['c'] + k, len(d['S']) - 1), 18:36]        # recorded torque (torque-corrected rollout)
                    r['x'][R.TAC[d['side']]] = R.tactile(d['S'], d['side'], d['c'], d['mode'], k, r['x'][R.WIDTH[d['side']]] < .010); r['hist'].push(r['x'])
                _, z = tokens_of(enc, [r['hist'] for r in rolls])
                chunk = net(p.qpos(np.stack([r['x'] for r in rolls]), None), dummy, None)[0][..., :18].cpu().numpy() * astd + amean
                for n, r in enumerate(rolls):
                    d = r['d']; side, S, c = d['side'], d['S'], d['c']; s, w = ARM[side], R.WIDTH[side]; r['z'].append(z[n])
                    if r['q'] == 'return' and r['trigger'] < 0:
                        r['high'] = r['high'] + 1 if z[n][COL[side]] > th else 0
                        if r['high'] >= RUN:                     # miss detected: retrace own path (recorded approach, then own commands)
                            r['trigger'] = k; own = [S[t, s] for t in range(c - BEFORE, c + 1)] + [q[s] for q in r['cmd']]
                            r['path'] = own[::-1][1:]
                    if r['path']:
                        cmd = (r['cmd'][-1] if r['cmd'] else r['x'][:18]).copy(); cmd[s] = r['path'].pop(0); cmd[w] = .05
                        if not r['path']:
                            r['pol'] = R.make_policy(1., 10); r['path'] = None        # back at the pre-grasp pose: temporal ensemble cleared
                            r['path_done'] = k
                    else:
                        cmd = R.step(r['pol'], chunk[n], r['x'])
                    out, _ = r['grip'].apply(cmd, r['x']); r['cmd'].append(cmd); r['g'].append(out[[7, 16]]); r['x'][:18] = out; r['x'][[8, 17]] = out[[7, 16]] / 2
            net.backbones[0] = p.backbone
            if has_goal: net._goal_img = None
        for r in rolls:
            d, side = r['d'], r['d']['side']; S, c, s = d['S'], d['c'], ARM[side]; cmd, g = np.stack(r['cmd']), np.stack(r['g']); ev = events(g[:, COL[side]], cmd[:, s], S[c, s], S[c - BEFORE, s]); o = 'R' if side == 'L' else 'L'
            # after RETURN the re-close is judged after the return (the first close after the path is done)
            if r['q'] == 'return' and r.get('path_done') is not None:
                after = np.flatnonzero(g[r['path_done']:, COL[side]] < .010); rec = r['path_done'] + int(after[0]) if len(after) else -1
                ev.update(reclose=rec, back=1.0)
            miss = d['geom'][c, 4 + 2 * COL[side]:6 + 2 * COL[side]] * PX - goal[side]; end = cmd[ev['reclose'], s] if ev['reclose'] >= 0 else cmd[-1, s]; moved = pixel(side, end) - pixel(side, S[c, s])
            rows.append(dict(policy=name, off_x=miss[0], off_y=miss[1], move_x=moved[0], move_y=moved[1], err0=np.hypot(*miss), err1=np.hypot(*(miss - moved)), config=r['q'], run=d['run'], side=side, mode=d['mode'], **ev,
                             trigger=r['trigger'], z_max=float(np.max(np.stack(r['z'])[:30, COL[side]])), other_travel=np.rad2deg(np.sqrt(((cmd[-1, ARM[o]] - S[c, ARM[o]]) ** 2).mean())), jump=np.rad2deg(np.abs(np.diff(cmd[:, s], axis=0)).max())))
    d = pd.DataFrame(rows); d.to_csv(ROOT / f'analysis/progress_act/out/{name}_goalret_rollout.csv', index=False, float_format='%.4g')
    t = d.assign(opened=d.open >= 0, reclosed=d.reclose >= 0, back_ok=d.back >= .3, nearer=d.err1 < d.err0 - 2, triggered=d.trigger >= 0).groupby(['config', 'mode']).agg(
        n=('run', 'size'), triggered=('triggered', 'sum'), opened=('opened', 'sum'), back_ok=('back_ok', 'sum'), reclosed=('reclosed', 'sum'), nearer=('nearer', 'sum'), err_px_at_miss=('err0', 'median'), err_px_reclose=('err1', 'median'), other_travel=('other_travel', 'median'), jump=('jump', 'max'))
    print(t.round(2).to_string()); print(round(time.time() - start), 's')


def swap(p, name):
    """Held-out demo frames whose hand has a goal (automatic label): replace that hand's predicted goal by the one of a frame of another
    demo (same hand), keep v. Gain = change of the plan along the change of the goal / size of the goal change (1 = follows fully)."""
    import goal_act as G
    from regrasp_reach_eval import demo_episodes
    from progress_tokens import DATA
    net = p.model.model; assert hasattr(net, '_goal'), 'swap needs a goal-conditioned policy'
    rng = np.random.default_rng(0); rows = []
    for sp in ('test', 'eval'):
        lab = G.goal_labels(str(DATA), sp)
        for i, e in enumerate(demo_episodes(DATA, sp)):
            S = e['S'].astype(np.float32); ts = np.arange(0, len(S) - 1, 5)
            for h, side in enumerate('LR'):
                t = ts[lab[i, ts, h] > 0]
                if len(t): rows.append((sp, e['name'], side, h, S, e['img'], t))
    frames = [(r, t) for r in rows for t in r[6]][:LIMIT]; out = []; by_side = {sd: [f for f in frames if f[0][2] == sd] for sd in 'LR'}      # donors: same hand
    for a in range(0, len(frames), 32):
        part = frames[a:a + 32]
        S = np.stack([r[4][t] for r, t in part]); imgs = [r[5](int(t)) for r, t in part]
        net._goal_override = None; c0 = p(S, imgs, None); g = net._goal_last; dq0, v0 = g['dq'].clone(), g['v'].clone(); al = g['alpha'].mean(1).cpu().numpy()
        donor = [by_side[r[2]][j] for (r, _), j in zip(part, rng.integers(0, 1 << 30, len(part)) % np.array([len(by_side[r[2]]) for r, _ in part]))]
        dq1 = dq0.clone()      # donor goal = the donor frame's predicted goal POSE for its hand, as a change from this frame's pose
        Sd = np.stack([rd[4][td] for rd, td in donor]); imd = [rd[5](int(td)) for rd, td in donor]
        p(Sd, imd, None); gd = net._goal_last['dq'].clone()
        for n, ((r, t), (rd, td)) in enumerate(zip(part, donor)):
            h = r[3]; s = G.ARM[r[2]]
            goal_pose = torch.as_tensor(rd[4][td][s], device='cuda') + gd[n, rd[3]]
            dq1[n, h] = goal_pose - torch.as_tensor(r[4][t][s], device='cuda')
        net._goal_override = (dq1, v0); c1 = p(S, imgs, None); net._goal_override = None
        for n, ((r, t), (rd, td)) in enumerate(zip(part, donor)):
            if rd[1] == r[1]: continue
            h, s = r[3], G.ARM[r[2]]; ddq = (dq1[n, h] - dq0[n, h]).cpu().numpy()
            for k in (19, 49):
                dp = c1[n, k, s] - c0[n, k, s]
                out.append(dict(policy=name, split=r[0], ep=r[1], side=r[2], t=int(t), step=k + 1, v=float(v0[n, h]), alpha_mean=float(al[n, h]),
                                goal_change_deg=float(np.rad2deg(np.sqrt((ddq ** 2).mean()))), gain=float(dp @ ddq / (ddq @ ddq + 1e-12)),
                                cos=float(dp @ ddq / (np.linalg.norm(dp) * np.linalg.norm(ddq) + 1e-12)), plan_change_deg=float(np.rad2deg(np.sqrt((dp ** 2).mean())))))
    d = pd.DataFrame(out); d.to_csv(ROOT / f'analysis/progress_act/out/{name}_goalswap.csv', index=False, float_format='%.4g')
    print(d.groupby(['step', 'side']).agg(frames=('gain', 'size'), eps=('ep', 'nunique'), gain_median=('gain', 'median'), cos_mean=('cos', 'mean'), goal_change=('goal_change_deg', 'median'), plan_change=('plan_change_deg', 'median'), v=('v', 'mean'), alpha=('alpha_mean', 'mean')).round(2).to_string())


if __name__ == '__main__':
    torch.set_num_threads(3); mode, ck, name = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
    if mode == 'regrasp':
        import diagnose as D; D.regrasp(D.policy(str(ck)), name)
    else:
        {'rollout': rollout, 'swap': swap, 'demos': E.demos, 'reach': E.reach}[mode](E.Policy(ck), name)
    print(mode, name, 'peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
