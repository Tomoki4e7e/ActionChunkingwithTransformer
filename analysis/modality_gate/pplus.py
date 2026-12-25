"""Stage 1b (README.md, exploratory): P+ (reliability updated by cross-modal surprise) and Pw (P with transition frames weighted up).
  python pplus.py fit [--pilot]        -> out/models/{PP,Pw}_s<seed>_f<fold>.pt, *_cal.pt
  python pplus.py evaluate [--pilot]   -> out/pplus_results.md, pplus_*.csv
Uses stage1.py (data, P, concatenation results in out/errors.csv)."""
import json, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import stage1 as S
from stage1 import MODS, DEV, NF
M = len(MODS)
TGT = {'image': 16, 'joints': 18, 'torque': 18, 'ltouch': 8, 'rtouch': 8}
OFFS = np.cumsum([0] + [TGT[m] for m in MODS]); DT = int(OFFS[-1])
OWN = torch.zeros(M, DT, dtype=torch.bool)
for i in range(M): OWN[i, OFFS[i]:OFFS[i + 1]] = True
OWN = OWN.to(DEV)


# ------------------------------------------------------------------ data
def raw_signals(X):
    """current value of each modality (the first half of its input), before normalisation."""
    return {'image': X['image'][:, :2048], 'joints': X['joints'][:, :18], 'torque': X['torque'][:, :18], 'ltouch': X['ltouch'][:, :90], 'rtouch': X['rtouch'][:, :90]}


class Targets:
    """PCA (image 16, touch 8 each) and z-scoring of the cross-modal targets, fitted on the training demos."""
    def __init__(self, X):
        r = raw_signals(X); self.p = {}
        for m in MODS:
            v = r[m].astype(np.float64); mu = v.mean(0)
            if m in ('image', 'ltouch', 'rtouch'):
                _, _, Vt = np.linalg.svd(v[::3] - mu, full_matrices=False); P = Vt[:TGT[m]].T
            else:
                P = np.eye(v.shape[1])
            y = (v - mu) @ P; self.p[m] = (mu, P, y.mean(0), y.std(0) + 1e-6)

    def __call__(self, X):
        r = raw_signals(X)
        return torch.as_tensor(np.concatenate([((r[m] - self.p[m][0]) @ self.p[m][1] - self.p[m][2]) / self.p[m][3] for m in MODS], 1), dtype=torch.float32, device=DEV)


def demo_index(d):
    n = len(d['ep']); first = d['start'][np.searchsorted(d['start'], np.arange(n), 'right') - 1]; last = d['end'][np.searchsorted(d['start'], np.arange(n), 'right') - 1] - 1
    return np.maximum(np.arange(n) - 5, first), np.minimum(np.arange(n) + 5, last)


def robot_index(n, block=19):
    first = (np.arange(n) // block) * block; return np.maximum(np.arange(n) - 5, first)


# ------------------------------------------------------------------ model
class PPNet(nn.Module):
    """P's experts + cross-modal heads (now and +5 steps), each a Gaussian over the DT target channels (own modality ignored)."""
    def __init__(self, dims):
        super().__init__(); self.b = nn.ModuleDict({m: S.mlp(dims[m], 256, 2 * S.ARM_OUT + S.GRIP_OUT + 4 * DT) for m in MODS})

    def forward(self, X):
        y = torch.stack([self.b[m](X[m]) for m in MODS], 1)
        a, c = y.split([2 * S.ARM_OUT + S.GRIP_OUT, 4 * DT], -1)
        mn, ln, ma, la = c.split(DT, -1)
        return (*S.split_out(a), mn, ln.clamp(-8, 6), ma, la.clamp(-8, 6))


def cross_nll(mu, lv, y):
    z = .5 * (lv + (mu - y[:, None]) ** 2 / lv.exp())
    return (z * (~OWN)).sum() / ((~OWN).sum() * len(y))


def train_pp(dims, X, arm, grip, Y, Yn, seed):
    torch.manual_seed(seed); net = PPNet(dims).to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed); n = len(arm)
    for ep in range(S.EPOCHS):
        net.train()
        for b in torch.randperm(n, generator=g).split(512):
            b = b.to(DEV); mu, lv, lg, mn, ln, ma, la = net({m: X[m][b] for m in MODS})
            loss = S.nll(mu, lv, lg, arm[b][:, None], grip[b][:, None]) * M + cross_nll(mn, ln, Y[b]) * M + cross_nll(ma, la, Yn[b]) * M
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


def train_pw(dims, X, arm, grip, wgrip, seed):
    torch.manual_seed(seed); net = S.PNet(dims).to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed); n = len(arm)
    for ep in range(S.EPOCHS):
        net.train()
        for b in torch.randperm(n, generator=g).split(512):
            b = b.to(DEV); mu, lv, lg = net({m: X[m][b] for m in MODS})
            la = (.5 * (lv + (mu - arm[b][:, None]) ** 2 / lv.exp())).mean()
            bce = F.binary_cross_entropy_with_logits(lg, grip[b][:, None].expand_as(lg), reduction='none') * wgrip[b][:, None]
            loss = (la + bce.sum() / (wgrip[b].sum() * M)) * M
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def raw_pp(net, X, bs=4096):
    out = [net({m: X[m][a:a + bs] for m in MODS}) for a in range(0, len(X['joints']), bs)]
    return [torch.cat(o) for o in zip(*out)]


def surprise(o, Y, prev5):
    """u (N, M experts, M targets, 2): log mean z^2 of expert m's prediction of n at t (now) and of its prediction made at t-5 for t."""
    _, _, _, mn, ln, ma, la = o; p = torch.as_tensor(prev5, device=DEV); out = []
    for mu, lv in ((mn, ln), (ma[p], la[p])):
        z2 = (mu - Y[:, None]) ** 2 / lv.exp()
        out.append(torch.stack([z2[..., OFFS[j]:OFFS[j + 1]].mean(-1) for j in range(M)], -1).clamp_min(1e-6).log())
    return torch.stack(out, -1)                                                                     # (N, M, M, 2)


class Cal(nn.Module):
    """per expert x hand: log variance scale (arms), log temperature (grippers); per expert x group x other modality x (now, ahead): a >= 0."""
    def __init__(self, center):
        super().__init__(); self.register_buffer('center', center)
        self.ls, self.lt = nn.Parameter(torch.zeros(M, 2)), nn.Parameter(torch.zeros(M, 2))
        self.a = nn.Parameter(torch.full((M, 4, M, 2), -4.))
        self.register_buffer('mask', (~torch.eye(M, dtype=torch.bool))[:, None, :, None].expand(M, 4, M, 2).float())

    def infl(self, u):
        a = F.softplus(self.a) * self.mask; return torch.einsum('bmnk,mgnk->bmg', u - self.center, a)          # (B, M, 4)

    def apply(self, mu, lv, lg, u):
        f = self.infl(u)
        var = lv.exp() * (self.ls[None, :, :, None, None] + f[:, :, :2, None, None]).exp()
        lgc = lg / (self.lt[None, :, :, None] + f[:, :, 2:, None]).exp()
        return mu, var, lgc


def fit_cal(mu, lv, lg, u, arm, grip, steps=600):
    cal = Cal(u.mean(0)).to(DEV)
    with torch.no_grad(): cal.ls.copy_(((mu - arm[:, None]) ** 2 / lv.exp()).mean((0, 3, 4)).log())
    opt = torch.optim.Adam(cal.parameters(), 0.05)
    for _ in range(steps):
        m, v, l = cal.apply(mu, lv, lg, u)
        loss = (.5 * (v.log() + (m - arm[:, None]) ** 2 / v)).mean() + F.binary_cross_entropy_with_logits(l, grip[:, None].expand_as(l))
        opt.zero_grad(); loss.backward(); opt.step()
    return cal.eval()


def fuse(mu, var, lgc):
    pa = torch.exp(-var.log().mean((3, 4))); p = torch.sigmoid(lgc); pg = 1 / ((p * (1 - p)).mean(-1) + 1e-3)
    wa, wg = pa / pa.sum(1, keepdim=True), pg / pg.sum(1, keepdim=True)
    m = (wa[..., None, None] * mu).sum(1); v = (wa[..., None, None] * (var + mu ** 2)).sum(1) - m ** 2
    return m, v.clamp_min(1e-6), (wg[..., None] * lgc).sum(1), torch.cat([wa.transpose(1, 2), wg.transpose(1, 2)], 1)


# ------------------------------------------------------------------ fit
def setup():
    tr = S.demo_split('train'); S.ASD = tr['arm'].std(0) + 1e-6; norm = S.Norm(tr['X']); tg = Targets(tr['X'])
    X, arm, grip = S.tensors(tr, norm); prev5, next5 = demo_index(tr); Y = tg(tr['X']); Yn = Y[torch.as_tensor(next5, device=DEV)]
    dims = {m: tr['X'][m].shape[1] for m in MODS}
    fl = S.folds(len(tr['names'])); idx = [np.flatnonzero(np.isin(tr['ep'], f)) for f in fl]
    return tr, norm, tg, X, arm, grip, prev5, Y, Yn, dims, idx


def fit():
    tr, norm, tg, X, arm, grip, prev5, Y, Yn, dims, idx = setup(); log = {}
    # transition weights of Pw, per hand and horizon
    trans = (tr['grip'] > .5) != tr['now_closed'][:, :, None]; wg = np.ones_like(tr['grip'])
    for s in range(2):
        for h in range(4):
            t = trans[:, s, h]; wg[t, s, h] = min(20., (~t).sum() / max(t.sum(), 1))
    log['Pw_factors'] = wg.max((0,)).round(2).tolist(); wg = torch.as_tensor(wg, device=DEV)
    for seed in S.SEEDS:
        for kind in ('PP', 'Pw'):
            nets, outs = [], []
            for f in range(NF):
                rest = np.setdiff1d(np.arange(len(arm)), idx[f]); rt = torch.as_tensor(rest, device=DEV); t0 = time.time()
                path = S.MODELS / f'{kind}_s{seed}_f{f}.pt'
                if kind == 'PP':
                    net = PPNet(dims).to(DEV)
                    if path.is_file(): net.load_state_dict(torch.load(path)); net.eval()
                    else: net = train_pp(dims, {m: X[m][rt] for m in MODS}, arm[rt], grip[rt], Y[rt], Yn[rt], seed)
                else:
                    net = S.PNet(dims).to(DEV)
                    if path.is_file(): net.load_state_dict(torch.load(path)); net.eval()
                    else: net = train_pw(dims, {m: X[m][rt] for m in MODS}, arm[rt], grip[rt], wg[rt], seed)
                torch.save(net.state_dict(), path); nets.append(net); print(kind, seed, f, f'{time.time() - t0:.0f} s', flush=True)
            if kind == 'PP':
                order = np.concatenate(idx); mus, lvs, lgs, us = [], [], [], []
                for net, ix in zip(nets, idx):
                    # the fold's episodes in one pass; prev5 stays inside the episode, hence inside the fold
                    loc = {g: i for i, g in enumerate(ix)}; o = raw_pp(net, {m: X[m][torch.as_tensor(ix, device=DEV)] for m in MODS})
                    u = surprise(o, Y[torch.as_tensor(ix, device=DEV)], np.array([loc[p] for p in prev5[ix]]))
                    mus.append(o[0]); lvs.append(o[1]); lgs.append(o[2]); us.append(u)
                ot = torch.as_tensor(order, device=DEV)
                cal = fit_cal(torch.cat(mus), torch.cat(lvs), torch.cat(lgs), torch.cat(us), arm[ot], grip[ot])
                torch.save(cal.state_dict(), S.MODELS / f'PP_s{seed}_cal.pt')
                log[f'PP_s{seed}_a'] = (F.softplus(cal.a) * cal.mask).detach().cpu().numpy().round(3).tolist()
            else:
                cal = S.oof_cal('P', nets, X, arm, grip, idx); torch.save({k: v.cpu() for k, v in cal.items()}, S.MODELS / f'Pw_s{seed}_cal.pt')
    json.dump(log, open(S.OUT / 'pplus_fit.json', 'w'))


# ------------------------------------------------------------------ predict
def loader(dims):
    out = {}
    for seed in S.SEEDS:
        pp = []
        for f in range(NF):
            n = PPNet(dims).to(DEV); n.load_state_dict(torch.load(S.MODELS / f'PP_s{seed}_f{f}.pt')); pp.append(n.eval())
        cal = Cal(torch.zeros(M, M, 2)).to(DEV); cal.load_state_dict(torch.load(S.MODELS / f'PP_s{seed}_cal.pt')); out['PP', seed] = (pp, cal.eval())
        pw = []
        for f in range(NF):
            n = S.PNet(dims).to(DEV); n.load_state_dict(torch.load(S.MODELS / f'Pw_s{seed}_f{f}.pt')); pw.append(n.eval())
        out['Pw', seed] = (pw, {k: v.to(DEV) for k, v in torch.load(S.MODELS / f'Pw_s{seed}_cal.pt').items()})
        p = []
        for f in range(NF):
            n = S.PNet(dims).to(DEV); n.load_state_dict(torch.load(S.MODELS / f'P_s{seed}_f{f}.pt')); p.append(n.eval())
        out['P', seed] = (p, {k: v.to(DEV) for k, v in torch.load(S.MODELS / f'P_s{seed}_cal.pt').items()})
    return out


@torch.no_grad()
def predict(models, kind, seed, X, Y=None, prev5=None):
    nets, cal = models[kind, seed]; parts = []
    for net in nets:
        if kind == 'PP':
            o = raw_pp(net, X); u = surprise(o, Y, prev5); parts.append(fuse(*cal.apply(o[0], o[1], o[2], u)))
        else:
            parts.append(S.fused('P', net, cal, X))
    return S.ensemble(parts)


# ------------------------------------------------------------------ evaluate
def evaluate():
    from scipy.stats import spearmanr
    tr, norm, tg, *_ , dims, idx = setup(); models = loader(dims)
    te, ev = S.demo_split('test'), S.demo_split('eval'); off = len(te['names'])
    ho = dict(X={m: np.concatenate([te['X'][m], ev['X'][m]]) for m in MODS}, ep=np.concatenate([te['ep'], ev['ep'] + off]), names=te['names'] + ev['names'],
              **{k: np.concatenate([te[k], ev[k]]) for k in ('arm', 'grip', 't', 'S', 'now_closed')})
    ho['start'] = np.r_[te['start'], ev['start'] + len(te['ep'])]; ho['end'] = np.r_[te['end'], ev['end'] + len(te['ep'])]
    fo = json.load(open(S.ROOT / 'analysis/regrasp_folds/folds.json')); rg = {n for g in 'AB' for _, n in fo[g]}; is_rg = np.array([n in rg for n in ho['names']])[ho['ep']]
    Xh = norm(ho['X']); Yh = tg(ho['X']); p5, _ = demo_index(ho); st = S.stages(ho); rep = ['# Stage 1b: P+ and Pw (exploratory; generated by pplus.py evaluate)']
    pred = {(k, s): predict(models, k, s, Xh, Yh, p5) for k in ('P', 'PP', 'Pw') for s in S.SEEDS}
    concat = pd.read_csv(S.OUT / 'errors.csv'); concat = concat[(concat.kind == 'concat') & (concat.subset == 'normal')][['arm_rmse_deg_h10_20', 'grip_balacc_transition']].mean()
    nm = torch.as_tensor(~is_rg, device=DEV); rows, verdict = [], {}
    rng = np.random.default_rng(0); nulls = [np.stack([S.shifted(st[:, 0], ho, rng), S.shifted(st[:, 1], ho, rng)], 1) for _ in range(100 if S.PILOT else 500)]
    sub_ix = np.random.default_rng(1).choice(len(ho['ep']), min(2000, len(ho['ep'])), replace=False)
    rng3 = np.random.default_rng(2); donor = np.array([rng3.choice(np.flatnonzero(ho['ep'] != e)) for e in ho['ep'][sub_ix]])
    # dressing: firm stage, the hand does not open within 2 s
    rb = S.robot_split(); Xr = norm(rb['X']); Yr = tg(rb['X']); p5r = robot_index(len(rb['k'])); keep = rb['k'] >= 6; si = (rb['side'] == 'R').astype(int)
    rob = []
    for kind in ('P', 'PP', 'Pw'):
        W = {s: pred[kind, s][3].cpu().numpy() for s in S.SEEDS}; r = dict(kind=kind)
        r['arm_rmse'] = np.mean([S.arm_rmse_deg(pred[kind, s][0][nm], ho['arm'][~is_rg]) for s in S.SEEDS])
        r['balacc'] = np.mean([S.bal_acc_transition(pred[kind, s][2][nm], ho['grip'][~is_rg], ho['now_closed'][~is_rg]) for s in S.SEEDS])
        c1 = []
        for g in range(4):
            h = g % 2; obs = np.mean([S.eta2(W[s][:, g], st[:, h]) for s in S.SEEDS]); null = [np.mean([S.eta2(W[s][:, g], n_[:, h]) for s in S.SEEDS]) for n_ in nulls]
            c1.append(obs > np.quantile(null, .95)); r[f'eta2_{S.GROUPS[g]}'] = f'{obs:.3f}/{np.quantile(null, .95):.3f}'
        diff = [np.mean([np.abs(W[s][:, a] - W[s][:, b]).sum(-1).mean() for s in S.SEEDS]) for a, b in ((0, 2), (1, 3))]
        r['c1'] = bool(sum(c1) >= 3 and c1[2] and c1[3] and min(diff) > .1)
        meds = []
        for i, a in enumerate(S.SEEDS):
            for b in S.SEEDS[i + 1:]:
                rs = [np.corrcoef(W[a][:, g, j], W[b][:, g, j])[0, 1] for g in range(4) for j in range(M) if W[a][:, g, j].std() > .02 and W[b][:, g, j].std() > .02]
                meds.append(np.median(rs) if rs else np.nan)
        r['seed_r'] = np.round(meds, 3).tolist(); r['c2'] = bool(np.all(np.array(meds) >= .7))
        eff = np.zeros((len(S.SEEDS), len(sub_ix), 4, M)); Xs = {m: Xh[m][sub_ix] for m in MODS}; Xp = {m: Xh[m][p5[sub_ix]] for m in MODS}
        for k_, s in enumerate(S.SEEDS):
            def run(Xt, Xq, Yt):
                # PP: the frame and the one 5 steps before as a 2-row block per sample (prev5 = row 0 of the block)
                if kind != 'PP': return predict(models, kind, s, Xt)
                Xc = {m: torch.stack([Xq[m], Xt[m]], 1).flatten(0, 1) for m in MODS}; Yc = torch.stack([tg_prev(Yt), Yt], 1).flatten(0, 1)
                o = predict(models, kind, s, Xc, Yc, np.repeat(np.arange(0, 2 * len(Yt), 2), 2)); return [x[1::2] for x in o]
            tg_prev = lambda Yt: Yt                     # the target at t-5 is not used by the prediction (only Y at t is compared)
            Ys = Yh[sub_ix]; mu0, _, lg0, _ = run(Xs, Xp, Ys); p0 = torch.sigmoid(lg0)
            for j, m in enumerate(MODS):
                X2, Xq2 = dict(Xs), dict(Xp); X2[m] = Xh[m][donor]; Xq2[m] = Xh[m][p5[donor]]
                Y2 = Ys.clone(); Y2[:, OFFS[j]:OFFS[j + 1]] = Yh[donor][:, OFFS[j]:OFFS[j + 1]]
                mu1, _, lg1, _ = run(X2, Xq2, Y2)
                eff[k_, :, :2, j] = torch.sqrt(((mu1 - mu0) ** 2).mean((2, 3))).cpu().numpy(); eff[k_, :, 2:, j] = (torch.sigmoid(lg1) - p0).abs().mean(-1).cpu().numpy()
        E = eff.mean(0); Wm = np.mean([W[s][sub_ix] for s in S.SEEDS], 0)
        rho = spearmanr(Wm.mean(0).ravel(), E.mean(0).ravel())[0]
        within = [spearmanr(Wm[:, g, j], E[:, g, j])[0] for g in range(4) for j in range(M) if Wm[:, g, j].std() > .05]
        r['swap_rho'] = round(float(rho), 3); r['swap_within'] = f'{np.mean(np.array(within) > .1):.0%} of {len(within)}'
        r['c3'] = bool(rho >= .6 and len(within) and np.mean(np.array(within) > .1) >= .7)
        r['c4'] = bool(r['arm_rmse'] <= 1.05 * concat.arm_rmse_deg_h10_20 and r['balacc'] >= concat.grip_balacc_transition - .03)
        # dressing false opens
        fo_ = []
        for s in S.SEEDS:
            p = torch.sigmoid(pred[kind, s][2]).cpu().numpy(); share = []
            for h in range(2):
                msk = (~is_rg) & (st[:, h] == 2) & (ho['grip'][:, h, 2] > .5); share.append(((1 - p[msk, h, 2]) > .5).mean())
            fo_.append(np.mean(share))
        r['dress_false_open'] = float(np.mean(fo_))
        # robot scenes
        cnt = {'miss': [], 'ctrl': [], 'real': []}; wt = {'miss': [], 'ctrl': []}
        for s in S.SEEDS:
            mu, v, lg, w = predict(models, kind, s, Xr, Yr, p5r); p = torch.sigmoid(lg).cpu().numpy(); w = w.cpu().numpy()
            own = np.where(si == 0, MODS.index('ltouch'), MODS.index('rtouch'))
            df = pd.DataFrame(dict(run=rb['run'], side=rb['side'], mode=rb['mode'], p_open20=1 - p[np.arange(len(si)), si, 2], w_touch=w[np.arange(len(si)), 2 + si, own]))[keep]
            g_ = df.groupby(['run', 'side', 'mode']).mean(numeric_only=True).reset_index(); g_['kind'] = kind; g_['seed'] = s; rob.append(g_)
            for md in cnt: cnt[md].append(int((g_[g_['mode'] == md].p_open20 > .5).sum()))
            for md in wt: wt[md].append(g_[g_['mode'] == md].w_touch.mean())
        r.update(miss_open=f"{int(np.median(cnt['miss']))}/45 {cnt['miss']}", ctrl_open=f"{int(np.median(cnt['ctrl']))}/45 {cnt['ctrl']}", real_open=f"{int(np.median(cnt['real']))}/25 {cnt['real']}",
                 w_touch_miss=round(float(np.mean(wt['miss'])), 3), w_touch_ctrl=round(float(np.mean(wt['ctrl'])), 3))
        r['_miss'], r['_ctrl'] = int(np.median(cnt['miss'])), int(np.median(cnt['ctrl'])); rows.append(r)
    t = pd.DataFrame(rows); pfo = t.set_index('kind').loc['P', 'dress_false_open']
    for i, r in t.iterrows():
        if r.kind == 'P': continue
        verdict[r.kind] = dict(stage1_criteria=bool(r.c1 and r.c2 and r.c3 and r.c4), synthetic_miss_open=bool(r._miss >= 26), firm_ctrl_open=bool(r._ctrl <= 5),
                               dressing=bool(r.dress_false_open <= pfo + .02))
        verdict[r.kind]['all'] = all(verdict[r.kind].values())
    pd.concat(rob).to_csv(S.OUT / 'pplus_robot.csv', index=False, float_format='%.4f'); t.drop(columns=['_miss', '_ctrl']).to_csv(S.OUT / 'pplus_summary.csv', index=False)
    rep += ['concatenation (stage 1, normal held-out): arm %.3f deg, transition bal. acc. %.3f' % (concat.arm_rmse_deg_h10_20, concat.grip_balacc_transition),
            t.drop(columns=['_miss', '_ctrl']).T.to_string(), '', 'verdict', json.dumps(verdict, indent=1)]
    fit_log = json.load(open(S.OUT / 'pplus_fit.json'))
    a = np.mean([np.array(fit_log[f'PP_s{s}_a']) for s in S.SEEDS], 0)                   # (M expert, 4 group, M target, 2)
    rep += ['', 'P+ a coefficients (3-seed mean), gripper groups, rows = expert, columns = surprised about (now + ahead):']
    for g in (2, 3):
        rep.append(S.GROUPS[g] + '\n' + pd.DataFrame(a[:, g].sum(-1), index=MODS, columns=MODS).round(3).to_string())
    txt = '\n'.join(rep); (S.OUT / 'pplus_results.md').write_text(txt); print(txt)


if __name__ == '__main__':
    S.OUT.mkdir(parents=True, exist_ok=True); S.MODELS.mkdir(parents=True, exist_ok=True)
    {'fit': fit, 'evaluate': evaluate}[sys.argv[1]]()
