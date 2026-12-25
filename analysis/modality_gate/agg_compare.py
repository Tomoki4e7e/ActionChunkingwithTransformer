"""Aggregation rules applied identically to all 18 outputs vs the current gripper-specific rule (README: "Aggregation without the gripper-specific rule").
Evaluation only, no robot, no training.
  python agg_compare.py <ckpt> <name>      -> out/agg_<name>_rollout.csv, out/agg_<name>_demos.csv, summary printed
Rollout = the torque-corrected closed loop of analysis/next_contact/eval_goal_act.py, config plain (no RETURN), with the aggregation rule swapped.
Demos = held-out demos (test + eval), open loop, a plan at every frame."""
import json, resource, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_act      # noqa: F401  (installs the ⑬ split from modality_split.json, refuses nothing else)
from eval_act import G
E, R, live, ARM, COL, events, real_episodes, W = G.E, G.R, G.live, G.ARM, G.COL, G.events, G.real_episodes, G.W
H = 50
ARMS = [*range(7), *range(9, 16)]
import os, itertools
LIMIT = int(os.environ['SMOKE_LIMIT']) if os.environ.get('SMOKE_LIMIT') else None


def motion(side, cmd_s, pose, o):
    """arm motion from the pose at the close: rms joint change (deg) and hand displacement in the image (px, linear fit), at the
    opening o (index into cmd_s) and after 10 / 30 / 60 steps."""
    def at(i):
        i = min(i, len(cmd_s) - 1); q = cmd_s[i]
        return float(np.rad2deg(np.sqrt(((q - pose) ** 2).mean()))), float(np.linalg.norm(E.pixel(side, q) - E.pixel(side, pose)))
    out = {}
    if o is not None and o >= 0:
        out['travel_open'], out['px_open'] = at(max(o - 1, 0))
    for k in (10, 30, 60):
        out[f'travel_{k}'], out[f'px_{k}'] = at(k - 1)
    return out


class Agg:
    """Covering plans of the last H steps; weights by kind; same for every output channel."""
    def __init__(self, kind, par=None):
        self.kind, self.par, self.chunks, self.t = kind, par, deque(), 0

    def __call__(self, chunk, state=None):
        self.chunks.append((self.t, np.asarray(chunk, np.float64)))
        while self.t - self.chunks[0][0] >= H:
            self.chunks.popleft()
        age = np.array([self.t - q for q, _ in self.chunks]); cov = np.stack([c[self.t - q] for q, c in self.chunks])
        if self.kind == 'raw':
            w = (age == 0).astype(float)
        elif self.kind == 'new':
            w = np.exp(-age / self.par)
        elif self.kind == 'last':
            w = (age < self.par).astype(float)
        self.t += 1
        return w @ cov / w.sum()


class Live:
    """The controller's own ChunkPolicy._ensemble_step (k = 0.01), with or without the gripper rule."""
    def __init__(self, weight, fade):
        self.p = R.make_policy(weight, fade)

    def __call__(self, chunk, state):
        return R.step(self.p, chunk, state)


class Mix:
    """Fixed split (secondary setting for ⑭): arm and all other channels = the controller's plain ensemble (k = 0.01, no gripper rule);
    gripper channels 7, 8, 16, 17 = the newest plan's first action only. No fade, no state-triggered switching."""
    def __init__(self):
        self.p = R.make_policy(None, None)

    def __call__(self, chunk, state):
        out = np.array(R.step(self.p, chunk, state), np.float64); c = np.asarray(chunk, np.float64)
        out[[7, 8, 16, 17]] = c[0, [7, 8, 16, 17]]
        return out


class Reset:
    """B: plain ACT ensemble (k = 0.01) for all channels; when the 3 newest plans disagree with it (D = max_c |d_c| / s_c > tau), every plan
    queried more than 2 steps earlier fades out over 10 steps, for all channels. s, tau from the training demos (calibrate)."""
    def __init__(self, s, tau, k=.01, fade=10):
        self.s, self.tau, self.k, self.fade, self.chunks, self.start, self.t, self.trig, self.D = s, tau, k, fade, deque(), {}, 0, 0, []

    def __call__(self, chunk, state=None):
        t = self.t; self.chunks.append((t, np.asarray(chunk, np.float64)))
        while t - self.chunks[0][0] >= H:
            self.start.pop(self.chunks.popleft()[0], None)
        qs = np.array([q for q, _ in self.chunks]); cov = np.stack([c[t - q] for q, c in self.chunks]); age = t - qs
        mult = np.array([max(0., 1 - (t - self.start[q]) / self.fade) if q in self.start else 1. for q in qs])
        w = np.exp(-self.k * np.arange(len(qs))) * mult; ens = w @ cov / w.sum()
        nw = np.where(age < 3, np.exp(-age.astype(float)), 0.); self.d = nw @ cov / nw.sum() - ens
        D = float(np.max(np.abs(self.d) / self.s)) if self.s is not None else 0.; self.D.append(D)
        if D > self.tau:
            self.trig += 1
            for q in qs[age > 2]:
                self.start.setdefault(q, t)
        self.t += 1
        return ens


def calibrate(p, name):
    """s_c and tau of Reset from the 100 training demos (open loop, a plan at every frame)."""
    path = HERE / f'out/reset_{name}.npz'
    if path.is_file():
        z = np.load(path); return z['s'], float(z['tau'])
    ds, n = [], 0
    for e, f, hold in itertools.islice(E.demo_set(p, ('train',)), LIMIT and 3):
        S = e['S'].astype(np.float64); T = len(S) - 1
        chunks = p(S[:T].astype(np.float32), [e['img'](t) for t in range(T)], None)
        r = Reset(None, np.inf); d = []
        for t in range(T):
            r(chunks[t]); d.append(r.d)
        ds.append(np.stack(d)); n += 1
    s = np.concatenate(ds).std(0); s = np.maximum(s, 1e-6)
    tau = float(np.quantile([np.max(np.abs(d) / s) for d in ds], .95))
    np.savez(path, s=s, tau=tau, demos=n); print(f'calibrated on {n} training demos: tau {tau:.3f}', flush=True)
    return s, tau


RULES = {'plain': lambda: Live(None, None), 'raw': lambda: Agg('raw'), 'new2': lambda: Agg('new', 2.), 'new5': lambda: Agg('new', 5.),
         'last3': lambda: Agg('last', 3), 'last5': lambda: Agg('last', 5), 'ref': lambda: Live(1., 10), 'mix': lambda: Mix()}


def rollout(p, name):
    todo, rows = R.scenes()[:LIMIT], []
    amean, astd = p.stats['action_mean'][:18], p.stats['action_std'][:18]; net = p.model.model
    for a in range(0, len(todo), 8):
        data = []
        with ThreadPoolExecutor(4) as pool:
            for run, side, c, mode in todo[a:a + 8]:
                e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); ts = range(max(0, c - 49), c + 1)
                data.append(dict(run=run, side=side, c=c, mode=mode, S=e['S'].astype(np.float64), ts=ts, img=list(pool.map(e['img'], ts))))
        rolls = []
        for i, d in enumerate(data):
            S, c = d['S'], d['c']; pre = p(S[d['ts'].start:c].astype(np.float32), d['img'][:-1], None)
            x = S[c].copy(); o = R.TAC['R' if d['side'] == 'L' else 'L']; x[o] = S[c - 1, o]
            for q, make in RULES.items():
                agg = make()
                for k, chunk in enumerate(pre): agg(chunk, S[d['ts'].start + k])
                rolls.append(dict(d=d, i=i, q=q, agg=agg, grip=live.BinaryGrippers(), x=x.copy(), cmd=[], g=[]))
        frozen = torch.stack([torch.from_numpy(np.ascontiguousarray(d['img'][-1])).permute(2, 0, 1).float().div(255) for d in data]).cuda()
        with torch.inference_mode():
            fixed = R.Fixed(); f, pos = p.backbone(p.model.image_input(frozen[:, None])[:, 0]); fixed.features, fixed.pos = f[0], pos[0]
            net.backbones[0] = fixed; fixed.index = torch.tensor([r['i'] for r in rolls]).cuda(); dummy = torch.zeros(len(rolls), 1, 3, 240, 320, device='cuda')
            try:
                for k in range(W):
                    for r in rolls:
                        d = r['d']; r['x'][18:36] = d['S'][min(d['c'] + k, len(d['S']) - 1), 18:36]
                        r['x'][R.TAC[d['side']]] = R.tactile(d['S'], d['side'], d['c'], d['mode'], k, r['x'][R.WIDTH[d['side']]] < .010)
                    chunk = net(p.qpos(np.stack([r['x'] for r in rolls]), None), dummy, None)[0][..., :18].cpu().numpy() * astd + amean
                    for n, r in enumerate(rolls):
                        cmd = r['agg'](chunk[n], r['x']); out, _ = r['grip'].apply(cmd, r['x'])
                        r['cmd'].append(cmd); r['g'].append(out[[7, 16]]); r['x'][:18] = out; r['x'][[8, 17]] = out[[7, 16]] / 2
            finally:
                net.backbones[0] = p.backbone
        for r in rolls:
            d, side = r['d'], r['d']['side']; S, c, s = d['S'], d['c'], ARM[side]; cmd, g = np.stack(r['cmd']), np.stack(r['g'])
            ev = events(g[:, COL[side]], cmd[:, s], S[c, s], S[c - 15, s])
            step = np.rad2deg(np.abs(np.diff(np.r_[S[c:c + 1, :18], cmd][:, ARMS], axis=0)).max(1))
            rows.append(dict(policy=name, rule=r['q'], run=d['run'], side=side, mode=d['mode'], **ev, step95=np.quantile(step, .95), step_max=step.max(),
                             **motion(side, cmd[:, s], S[c, s], ev['open'])))
        print(f'rollout {a + 8}/{len(todo)}', flush=True)
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/agg_{name}_rollout.csv', index=False, float_format='%.4g'); return d


LEAD = 20        # selfclose: closed loop starts this many steps before the recorded close


TOUCH = os.environ.get('TOUCH', 'hold')


def touch(S, side, c, mode, k, closed):
    """hold: R.tactile (recorded touch up to 15 steps after the close, then held constant). vary: the touch keeps changing as recorded:
    ctrl / real = recorded touch at close + k (no hold); miss = empty-close pattern + the holding noise of the same scene's recorded firm touch
    (recorded touch at close + k minus its mean over close + 10 .. close + 40). Open hand: its baseline, as R.tactile."""
    if TOUCH == 'hold':
        return R.tactile(S, side, c, mode, k, closed)
    tac = R.TAC[side]; base = S[:5, tac].mean(0); t = min(c + k, len(S) - 1)
    if not closed:
        return base
    if mode in ('ctrl', 'real'):
        return S[t, tac]
    noise = S[t, tac] - S[c + 10:min(c + 41, len(S)), tac].mean(0)
    return base + R.EMPTY_NORM[side] * R.PATTERN[f'{R.KEY[side]}_u'] + noise


def selfclose(p, name):
    """Rollout in which each rule makes its own close: closed loop from LEAD steps before the recorded close, recorded images and torque
    until the rule's binary gripper has closed (width command 0), then the image frozen at that frame (as in rollout()). The touch of the
    hand: its open baseline until the own close, then (k steps after the own close) the recorded touch at close + k (ctrl, real) or the
    empty-close pattern (miss), as R.tactile. The other hand: its touch frozen at LEAD + 1 steps before the recorded close."""
    todo, rows = R.scenes()[:LIMIT], []
    amean, astd = p.stats['action_mean'][:18], p.stats['action_std'][:18]; net = p.model.model; N = LEAD + W
    for a in range(0, len(todo), 8):
        data = []
        with ThreadPoolExecutor(4) as pool:
            for run, side, c, mode in todo[a:a + 8]:
                e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); c0 = c - LEAD; ts = range(max(0, c0 - 49), min(c + LEAD + 1, len(e['S'])))
                data.append(dict(run=run, side=side, c=c, c0=c0, mode=mode, S=e['S'].astype(np.float64), ts=ts, img=list(pool.map(e['img'], ts))))
        with torch.inference_mode():       # features of every recorded frame the loop may show (c0 .. c + LEAD)
            feats, poss, base = [], None, []
            for d in data:
                base.append(sum(len(f) for f in feats)); k0 = d['c0'] - d['ts'].start
                fr = torch.stack([torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div(255) for im in d['img'][k0:]]).cuda()
                f, pos = p.backbone(p.model.image_input(fr[:, None])[:, 0]); feats.append(f[0]); poss = pos[0]
            fixed = R.Fixed(); fixed.features, fixed.pos = torch.cat(feats), poss
        rolls = []
        for i, d in enumerate(data):
            S, c0 = d['S'], d['c0']; k0 = c0 - d['ts'].start; pre = p(S[d['ts'].start:c0].astype(np.float32), d['img'][:k0], None)
            x = S[c0].copy(); o = R.TAC['R' if d['side'] == 'L' else 'L']; x[o] = S[c0 - 1, o]
            for q, make in RULES.items():
                agg = make()
                for k, chunk in enumerate(pre): agg(chunk, S[d['ts'].start + k])
                rolls.append(dict(d=d, i=i, q=q, agg=agg, grip=live.BinaryGrippers(), x=x.copy(), cmd=[], g=[], own=-1))
        last = [len(d['img']) - (d['c0'] - d['ts'].start) - 1 for d in data]
        with torch.inference_mode():
            net.backbones[0] = fixed; dummy = torch.zeros(len(rolls), 1, 3, 240, 320, device='cuda')
            try:
                for k in range(N):
                    idx = []
                    for r in rolls:
                        d = r['d']; S, c, side = d['S'], d['c'], d['side']; r['x'][18:36] = S[min(d['c0'] + k, len(S) - 1), 18:36]
                        frame = min(k if r['own'] < 0 else r['own'], last[r['i']]); idx.append(base[r['i']] + frame)
                        if r['own'] < 0:
                            r['x'][R.TAC[side]] = S[:5, R.TAC[side]].mean(0)
                        else:
                            r['x'][R.TAC[side]] = touch(S, side, c, d['mode'], k - r['own'], r['x'][R.WIDTH[side]] < .010)
                    fixed.index = torch.tensor(idx).cuda()
                    chunk = net(p.qpos(np.stack([r['x'] for r in rolls]), None), dummy, None)[0][..., :18].cpu().numpy() * astd + amean
                    for n, r in enumerate(rolls):
                        side = r['d']['side']; cmd = r['agg'](chunk[n], r['x']); out, _ = r['grip'].apply(cmd, r['x'])
                        r['cmd'].append(cmd); r['g'].append(out[[7, 16]]); r['x'][:18] = out; r['x'][[8, 17]] = out[[7, 16]] / 2
                        if r['own'] < 0 and out[R.WIDTH[side]] < .010:
                            r['own'] = k + 1
            finally:
                net.backbones[0] = p.backbone
        for r in rolls:
            d, side = r['d'], r['d']['side']; S, s = d['S'], ARM[side]; cmd, g = np.stack(r['cmd']), np.stack(r['g']); own = r['own']
            row = dict(policy=name, rule=r['q'], run=d['run'], side=side, mode=d['mode'], own_close=own - LEAD if own >= 0 else np.nan)
            if 0 <= own <= LEAD * 2:
                pose = cmd[own - 1, s]; before = cmd[own - 16, s] if own >= 16 else S[d['c0'] + own - 15, s]
                row.update(events(g[own:own + W, COL[side]], cmd[own:own + W, s], pose, before)); row.update(motion(side, cmd[own:own + W, s], pose, row['open']))
            step = np.rad2deg(np.abs(np.diff(np.r_[S[d['c0']:d['c0'] + 1, :18], cmd][:, ARMS], axis=0)).max(1))
            rows.append(dict(row, step95=np.quantile(step, .95), step_max=step.max()))
        print(f'selfclose {a + 8}/{len(todo)}', flush=True)
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/agg_{name}_selfclose.csv', index=False, float_format='%.4g'); return d


def smooth(x):
    """x (T, 14) rad -> per-step change (max over joints, deg) and jerk (deg/s^3, max over joints)."""
    return np.rad2deg(np.abs(np.diff(x, axis=0)).max(1)), np.rad2deg(np.abs(np.diff(x, 3, axis=0)).max(1)) * 1e3


def demos(p, name):
    rows, steps, jerks = [], {q: [] for q in [*RULES, 'demo']}, {q: [] for q in [*RULES, 'demo']}
    for e, f, hold in itertools.islice(E.demo_set(p), LIMIT and 2):
        S = e['S'].astype(np.float64); T = len(S) - 1
        chunks = p(S[:T].astype(np.float32), [e['img'](t) for t in range(T)], None)
        st, jk = smooth(S[:T + 1, ARMS]); steps['demo'].append(st); jerks['demo'].append(jk)
        for q, make in RULES.items():
            agg, g, cmd, closed = make(), live.BinaryGrippers(), [], []
            for t in range(T):
                c = agg(chunks[t], S[t]); out, _ = g.apply(c, S[t]); cmd.append(out); closed.append([g.closed[7], g.closed[16]])
            cmd, closed = np.stack(cmd), np.array(closed)
            st, jk = smooth(np.r_[S[:1, ARMS], cmd[:, ARMS]]); steps[q].append(st); jerks[q].append(jk)
            row = dict(policy=name, rule=q, split=e['src'], ep=e['name'], trig=getattr(agg, 'trig', np.nan))
            for h in (0, 1):
                held = hold[1:T + 1, h].astype(bool)          # demo holds at the step the command is for
                on = np.flatnonzero(held)
                # wrong opening: the binary gripper goes closed -> open while the demo still holds for the next 5 steps
                opens = [t for t in range(1, T) if closed[t - 1, h] and not closed[t, h] and hold[t + 1:t + 6, h].all()]
                lag = int(np.argmax(closed[on[0]:, h])) if len(on) and closed[on[0]:, h].any() else np.nan
                row.update({f'wrong_open_{"LR"[h]}': len(opens), f'held_{"LR"[h]}': int(held.sum()),
                            f'open_while_held_{"LR"[h]}': int((held & ~closed[:, h]).sum()) - (0 if np.isnan(lag) else lag), f'close_lag_{"LR"[h]}': lag})
            both = hold[1:T + 1].all(1).astype(bool)
            row['arm_err_two'] = float(np.rad2deg(np.abs(cmd[both][:, ARMS] - S[1:T + 1][both][:, ARMS]).mean())) if both.any() else np.nan
            row['n_two'] = int(both.sum()); rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(HERE / f'out/agg_{name}_demos.csv', index=False, float_format='%.4g')
    sm = pd.DataFrame([dict(rule=q, step95=np.quantile(np.concatenate(steps[q]), .95), step_max=np.concatenate(steps[q]).max(),
                            jerk95=np.quantile(np.concatenate(jerks[q]), .95)) for q in steps]).set_index('rule')
    return d, sm


def main():
    torch.set_num_threads(3); ck, name = Path(sys.argv[1]).resolve(), sys.argv[2]; start = time.time()
    p = E.Policy(ck)
    if sys.argv[3:4] == ['T']:
        rules = sys.argv[4].split(',') if len(sys.argv) > 4 else ['ref']; keep = dict(RULES); RULES.clear(); RULES.update({q: keep[q] for q in rules})
        rollout(p, name + '_T'); selfclose(p, name + '_T'); print('T done', round(time.time() - start), 's'); return
    if sys.argv[3:4] == ['M14']:
        rules = sys.argv[4].split(','); keep = dict(RULES); RULES.clear(); RULES.update({q: keep[q] for q in rules})
        r = selfclose(p, f'{name}_{TOUCH}'); r['closed'] = r.own_close.notna(); r['opened'] = r.open.fillna(-1) >= 0
        r['open_early'] = r.opened & (r.open < 15); r['open_late'] = r.opened & (r.open >= 15)
        t = r.pivot_table(index='rule', columns='mode', values='opened', aggfunc='sum').join(r.pivot_table(index='rule', columns='mode', values='closed', aggfunc='sum'), rsuffix='_closed')
        for col in ('open_early', 'open_late'):
            t = t.join(r.pivot_table(index='rule', columns='mode', values=col, aggfunc='sum'), rsuffix='_' + col)
        t['own_close_med'] = r.groupby('rule').own_close.median(); t['step_max'] = r.groupby('rule').step_max.max()
        text = f'== M14 selfclose {name} touch={TOUCH} (columns ctrl/miss/real = opened; *_closed; *_open_early = opened < 15 steps after the own close; *_open_late >= 15)\n{t.reindex(rules).round(2).to_string()}\n'
        if TOUCH == 'hold':
            d, sm = demos(p, name + '_M14'); g = d.groupby('rule')
            text += f"unseen demos (open loop): wrong openings while held {(g.wrong_open_L.sum() + g.wrong_open_R.sum()).to_dict()}, two-hand arm error (command vs next state) {g.apply(lambda x: np.average(x.arm_err_two.fillna(0), weights=x.n_two)).round(2).to_dict()}\n"
        text += f'{round(time.time() - start)} s\n'; print(text); open(HERE / 'out/agg_compare.txt', 'a').write(text); return
    if sys.argv[3:] == ['B']:
        sc, tau = calibrate(p, name); keep = {q: RULES[q] for q in ('plain', 'ref')}; RULES.clear()
        RULES.update(plain=keep['plain'], reset=lambda: Reset(sc, tau), ref=keep['ref'])
        r = selfclose(p, name + '_B'); d, sm = demos(p, name + '_B')
        r['closed'] = r.own_close.notna(); r['opened'] = r.open.fillna(-1) >= 0
        t = r.pivot_table(index='rule', columns='mode', values='opened', aggfunc='sum').join(r.pivot_table(index='rule', columns='mode', values='closed', aggfunc='sum'), rsuffix='_closed')
        t['own_close_med'] = r.groupby('rule').own_close.median(); t['step_max'] = r.groupby('rule').step_max.max()
        g = d.groupby('rule'); t['demo_wrong_open'] = g.wrong_open_L.sum() + g.wrong_open_R.sum(); t['demo_trig_eps'] = g.trig.apply(lambda x: int((x > 0).sum()))
        t['demo_trig_steps'] = g.trig.sum(); t['arm_err_two'] = g.apply(lambda x: np.average(x.arm_err_two.fillna(0), weights=x.n_two))
        t = t.join(sm[['step95', 'jerk95']])
        text = f'== B {name} (tau {tau:.3f})\n{t.reindex([*RULES]).round(2).to_string()}\n{round(time.time() - start)} s\n'; print(text); open(HERE / 'out/agg_compare.txt', 'a').write(text); return
    if sys.argv[3:] == ['selfclose']:
        r = selfclose(p, name); r['closed'] = r.own_close.notna(); r['opened'] = r.open.fillna(-1) >= 0
        t = r.pivot_table(index='rule', columns='mode', values='opened', aggfunc='sum').join(r.pivot_table(index='rule', columns='mode', values='closed', aggfunc='sum'), rsuffix='_closed')
        t['own_close_med'] = r.groupby('rule').own_close.median(); t['open_step_med'] = r[r.opened].groupby('rule').open.median()
        t['step95'] = r.groupby('rule').step95.median(); t['step_max'] = r.groupby('rule').step_max.max()
        text = f'== selfclose {name}\n{t.reindex([*RULES]).round(2).to_string()}\n{round(time.time() - start)} s\n'; print(text); open(HERE / 'out/agg_compare.txt', 'a').write(text); return
    r = rollout(p, name); d, sm = demos(p, name)
    t = r.assign(opened=r.open >= 0).pivot_table(index='rule', columns='mode', values='opened', aggfunc='sum')
    t['roll_step95'] = r.groupby('rule').step95.median(); t['roll_step_max'] = r.groupby('rule').step_max.max()
    g = d.groupby('rule')
    t['demo_wrong_open'] = g.wrong_open_L.sum() + g.wrong_open_R.sum()
    t['demo_eps_wrong'] = g.apply(lambda x: int(((x.wrong_open_L + x.wrong_open_R) > 0).sum()))
    t['open_while_held_%'] = 100 * (g.open_while_held_L.sum() + g.open_while_held_R.sum()) / (g.held_L.sum() + g.held_R.sum())
    t['close_lag_med'] = g.apply(lambda x: np.nanmedian(np.r_[x.close_lag_L, x.close_lag_R]))
    t['arm_err_two'] = g.apply(lambda x: np.average(x.arm_err_two.fillna(0), weights=x.n_two))
    t = t.join(sm[['step95', 'step_max', 'jerk95']])
    out = t.reindex([*RULES]).round(3)
    text = f'== {name} ({ck})\n{out.to_string()}\ndemo itself: {sm.loc["demo"].round(3).to_dict()}\n{round(time.time() - start)} s, peak {round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)} GB\n'
    print(text); open(HERE / 'out/agg_compare.txt', 'a').write(text)


if __name__ == '__main__':
    main()
