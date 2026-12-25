"""Pre-check: intent target (v1), aggregation-aware loss (v2), both (v3) vs observed widths (v0) in the small predictor (README, last section).
  python precheck_intent.py features      ④ image features of frames c-60 .. c+20 of the robot scenes -> cache/robot_long.npz
  python precheck_intent.py run           train 4 variants x 3 seeds, evaluate -> out_xform/intent_*.csv, out_xform/intent.txt"""
import os, sys, time
os.environ['EMPTY_XFORM'] = '1'
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import stage1 as S
torch.set_num_threads(3)
from tactile_empty_pattern import EmptyPattern
_PAT = EmptyPattern(ROOT / 'log/tactile_empty_pattern/both.npz')
S.xform = lambda X: _PAT.apply(np.asarray(X, np.float64)).astype(np.float32)        # same transform, the pattern file read once
LIMIT = int(os.environ['SMOKE_LIMIT']) if os.environ.get('SMOKE_LIMIT') else None
WC, BEFORE, AFTER, W, A = [7, 16], 60, 20, 100, 8
OPEN_W = .05


def robot_long():
    sys.path[:0] = [str(ROOT / 'analysis/miss_regrasp_eval')]
    import rollout as R, diagnose as D
    from features import image_features
    from regrasp_reach_eval import real_episodes
    p = D.policy(str(ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'))
    seen, cols = {}, {k: [] for k in ('S', 'img', 'key')}
    for run, side, c, mode in R.scenes():
        if (run, side, c) in seen: continue
        e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}'))); ts = np.arange(c - BEFORE, c + AFTER + 1)
        seen[(run, side, c)] = len(seen); cols['S'].append(e['S'][ts].astype(np.float32)); cols['img'].append(image_features(p, [e['img'](int(t)) for t in ts]))
        cols['key'].append(f'{run}|{side}|{c}'); print(run, side, flush=True)
    np.savez(S.CACHE / 'robot_long.npz', S=np.stack(cols['S']), img=np.stack(cols['img']), key=np.array(cols['key']))


# ------------------------------------------------------------------ targets
def onsets(w):
    """closing / opening motion onsets of one width trace (cause_check (iii))."""
    dw, out = np.diff(w), []
    for sign in (-1, 1):
        cross = np.flatnonzero((sign * (w[1:] - .025) > 0) & (sign * (w[:-1] - .025) <= 0)) + 1
        for x in cross:
            t = x - 1
            while t > 0 and sign * dw[t - 1] > .0005 and x - t < 40: t -= 1
            out.append((t, 'close' if sign < 0 else 'open'))
    return sorted(out)


def intent_trace(w):
    v = np.full(len(w), OPEN_W if w[0] > .025 else 0.)
    for t, kind in onsets(w):
        v[t:] = 0. if kind == 'close' else OPEN_W
    return v


def chunks(d, intent, amean, astd):
    st = d['S']; out = np.zeros((len(st), 50, 2), np.float32)
    for a, b in zip(d['start'], d['end']):
        tg = np.stack([intent_trace(st[a:b, w]) if intent else st[a:b, w] for w in WC], 1)
        for t in range(b - a):
            idx = np.minimum(np.arange(t + 1, t + 51), b - a - 1); out[a + t] = (tg[idx] - amean) / astd
    return torch.as_tensor(out, device=S.DEV)


def train(X, tg, first, variant, seed, dims):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = S.mlp(sum(dims.values()), 512, 100).to(S.DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    cat = torch.cat([X[m] for m in S.MODS], 1); n = len(cat); first = torch.as_tensor(first, device=S.DEV)
    agg = variant in ('v2', 'v3')
    for ep in range(S.EPOCHS if not LIMIT else 2):
        for b in torch.randperm(n, generator=g).split(512):
            b = b.to(S.DEV); loss = F.l1_loss(net(cat[b]).view(-1, 50, 2), tg[b])
            if agg:
                ok = b[b - first[b] >= A - 1]
                if len(ok):
                    idx = torch.stack([ok - a for a in range(A)])                          # (A, B)
                    y = net(cat[idx.flatten()]).view(A, len(ok), 50, 2)
                    J = 50 - (A - 1)
                    m = torch.stack([y[a, :, a:a + J] for a in range(A)]).mean(0)         # plan t-a, chunk index a+j-1 -> time t+j
                    loss = loss + F.l1_loss(m, tg[ok][:, :J])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


# ------------------------------------------------------------------ rules
class Rule:
    def __init__(self, kind):
        self.kind, self.chunks, self.t = kind, deque(), 0
        if kind == 'ref':
            import rt_control_ACT_xela  # noqa
            sys.path.insert(0, str(ROOT / 'analysis/miss_regrasp_eval')); import rollout as R; self.R = R; self.p = R.make_policy(1., 10)

    def __call__(self, chunk, state18):
        """chunk (50, 2) physical widths -> command widths (2,)."""
        if self.kind == 'ref':
            c18 = np.zeros((50, 18)); c18[:, WC] = chunk; return self.R.step(self.p, c18, state18)[WC]
        self.chunks.append((self.t, chunk))
        while self.t - self.chunks[0][0] >= 50: self.chunks.popleft()
        cov = np.stack([c[self.t - q] for q, c in self.chunks]); self.t += 1
        if self.kind == 'raw': return cov[-1]
        w = np.exp(-.01 * np.arange(len(cov))); return w @ cov / w.sum()


def binary():
    import rt_control_ACT_xela as live
    return live.BinaryGrippers()


def predict(net, Xn, amean, astd, bs=4096):
    with torch.no_grad():
        cat = torch.cat([Xn[m] for m in S.MODS], 1)
        return np.concatenate([net(cat[a:a + bs]).view(-1, 50, 2).cpu().numpy() for a in range(0, len(cat), bs)]) * astd + amean


def eval_demos(net, d, Xn, amean, astd, tag):
    P = predict(net, Xn, amean, astd); rows = []
    for a, b in zip(d['start'][:LIMIT], d['end'][:LIMIT]):
        st = d['S'][a:b].astype(np.float64)
        for rule in ('raw', 'plain', 'ref'):
            r, g, closed = Rule(rule), binary(), []
            for t in range(b - a):
                cmd = np.array(st[t, :18]); cmd[WC] = r(P[a + t], st[t, :18]); g.apply(cmd, st[t, :18]); closed.append([g.closed[7], g.closed[16]])
            closed = np.array(closed)
            for h, w in enumerate(WC):
                sw = np.flatnonzero(closed[1:, h] & ~closed[:-1, h]) + 1
                for t0, kind in onsets(st[:, w]):
                    if kind != 'close': continue
                    near = sw[np.abs(sw - t0) <= 15]; dl = int(near[np.argmin(np.abs(near - t0))] - t0) if len(near) else np.nan
                    rows.append(dict(tag=tag, rule=rule, kind='close', delay=dl))
                wrong = [t for t in range(1, b - a - 5) if closed[t - 1, h] and not closed[t, h] and (st[t:t + 6, w] < .025).all()]
                rows.append(dict(tag=tag, rule=rule, kind='wrong_open', n=len(wrong)))
    return rows


def eval_robot(net, norm, amean, astd, tag, z, scenes, R):
    """closed loop on the width and the touch of the hand (README)."""
    rows = []; key = {k: i for i, k in enumerate(z['key'])}
    for rule in ('raw', 'plain', 'ref'):
        sims = []
        for run, side, c, mode in scenes:
            i = key[f'{run}|{side}|{c}']; Sr = z['S'][i].astype(np.float64); img = z['img'][i].astype(np.float32)
            sims.append(dict(run=run, side=side, c=c, mode=mode, Sr=Sr, img=img, r=Rule(rule), g=binary(), hist=deque(maxlen=4), own=-1, x=Sr[0].copy(), ev=[]))
        base_cache = {}
        for k in range(BEFORE + W):
            feats = []
            for s in sims:
                side, w = s['side'], R.WIDTH[s['side']]; tac = R.TAC[side]
                fr = min(k if s['own'] < 0 else s['own'], BEFORE + AFTER)
                x = s['Sr'][fr].copy(); x[18:36] = s['Sr'][min(k, BEFORE + AFTER), 18:36]
                x[[w, w + 1]] = s['x'][[w, w + 1]]
                if s['run'] not in base_cache: base_cache[s['run']] = full_S(s['run'])
                Sfull = base_cache[s['run']]
                x[tac] = Sfull[:5, tac].mean(0) if s['own'] < 0 else R.tactile(Sfull, side, s['c'], s['mode'], k - s['own'], x[w] < .010)
                s['hist'].append((x, s['img'][fr])); feats.append(s['hist'])
            Xn = norm(inputs(feats, base_cache, sims))
            P = predict(net, Xn, amean, astd)
            for s, ch in zip(sims, P):
                w = R.WIDTH[s['side']]; cmd = s['hist'][-1][0][:18].copy(); cmd[WC] = s['r'](ch, cmd)
                out, sw = s['g'].apply(cmd, s['hist'][-1][0][:18]); s['x'][[w, w + 1]] = out[w], out[w] / 2
                if s['own'] < 0 and s['g'].closed[w]: s['own'] = k + 1
                if s['own'] >= 0 and any(n == ('left' if s['side'] == 'L' else 'right') and not cl for n, cl in sw): s['ev'].append(k + 1 - s['own'])
        for s in sims:
            own = s['own'] - BEFORE if s['own'] >= 0 else np.nan
            op = [e for e in s['ev'] if e <= W]
            rows.append(dict(tag=tag, rule=rule, mode=s['mode'], own=own, opened=len(op) > 0, open_at=op[0] if op else np.nan))
    return rows


_S = {}


def full_S(run):
    if run not in _S:
        from regrasp_reach_eval import real_episodes
        _S[run] = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')))['S'].astype(np.float64)
    return _S[run]


def inputs(hists, base_cache, sims):
    """stage-1 inputs (value and change since 3 steps earlier) from the fed history."""
    rows = {m: [] for m in S.MODS}
    for h, s in zip(hists, sims):
        (x, im), (xp, imp) = h[-1], h[0]
        Sx = S.xform(np.stack([x, xp]).astype(np.float32)); base = S.xform(base_cache[s['run']][:5].astype(np.float32)).mean(0)[36:216]
        raw = {'image': np.stack([im, imp]), 'joints': Sx[:, :18], 'torque': Sx[:, 18:36], 'ltouch': Sx[:, 126:216] - base[90:], 'rtouch': Sx[:, 36:126] - base[:90]}
        for m, v in raw.items(): rows[m].append(np.r_[v[0], v[0] - v[1]])
    return {m: np.stack(v) for m, v in rows.items()}


def main():
    if sys.argv[1] == 'features':
        robot_long(); return
    sys.path[:0] = [str(ROOT / 'analysis/miss_regrasp_eval'), str(ROOT / 'src')]
    import rollout as R
    start = time.time()
    tr = S.demo_split('train'); norm = S.Norm(tr['X']); X = norm(tr['X']); dims = {m: tr['X'][m].shape[1] for m in S.MODS}
    amean, astd = tr['S'][:, WC].mean(0), tr['S'][:, WC].std(0)
    first = tr['start'][np.searchsorted(tr['start'], np.arange(len(tr['ep'])), 'right') - 1]
    tg = {False: chunks(tr, False, amean, astd), True: chunks(tr, True, amean, astd)}
    te = {sp: S.demo_split(sp) for sp in ('test', 'eval')}; teX = {sp: norm(d['X']) for sp, d in te.items()}
    z = np.load(S.CACHE / 'robot_long.npz'); scenes = R.scenes()[:LIMIT]
    D, Rb = [], []
    for variant in ('v0', 'v1', 'v2', 'v3'):
        for seed in S.SEEDS:
            net = train(X, tg[variant in ('v1', 'v3')], first, variant, seed, dims); tag = f'{variant}_s{seed}'
            for sp in te: D += [dict(r, variant=variant, seed=seed) for r in eval_demos(net, te[sp], teX[sp], amean, astd, tag)]
            Rb += [dict(r, variant=variant, seed=seed) for r in eval_robot(net, norm, amean, astd, tag, z, scenes, R)]
            print(tag, round(time.time() - start), 's', flush=True)
            del net; torch.cuda.empty_cache()
    D, Rb = pd.DataFrame(D), pd.DataFrame(Rb)
    D.to_csv(S.OUT / 'intent_demos.csv', index=False); Rb.to_csv(S.OUT / 'intent_robot.csv', index=False)
    summary(D, Rb)


def summary(D, Rb):
    out = []
    cl = D[D.kind == 'close'].assign(timely=lambda x: x.delay.abs() <= 3)
    a = cl.groupby(['variant', 'rule', 'seed']).agg(demo_timely=('timely', 'mean'), demo_delay_med=('delay', 'median'))
    a['demo_wrong_open'] = D[D.kind == 'wrong_open'].groupby(['variant', 'rule', 'seed']).n.sum()
    Rb = Rb.assign(timely=(Rb.own.abs() <= 5))
    for m in ('ctrl', 'miss', 'real'):
        q = Rb[Rb['mode'] == m].groupby(['variant', 'rule', 'seed'])
        a[f'{m}_timely'] = q.timely.mean(); a[f'{m}_opened'] = q.opened.sum()
    a['own_med'] = Rb.groupby(['variant', 'rule', 'seed']).own.median()
    out.append('per variant x rule x seed (timely = share of closings within ±3 (demos) / c±5 (robot); opened = counts of 45 / 45 / 25)')
    out.append(a.round(2).to_string())
    bins = pd.cut(Rb.open_at, [-1, 3, 10, 20, 40, 1000], labels=['0-3', '4-10', '11-20', '21-40', '>40'])
    out.append('\nopening on synthetic + real misses by steps since the own close (counts summed over 3 seeds)')
    out.append(Rb[Rb['mode'] != 'ctrl'].assign(b=bins).pivot_table(index=['variant', 'rule'], columns='b', values='opened', aggfunc='sum', observed=False).to_string())
    txt = '\n'.join(out); print(txt); (S.OUT / 'intent.txt').write_text(txt + '\n')


if __name__ == '__main__':
    main()
