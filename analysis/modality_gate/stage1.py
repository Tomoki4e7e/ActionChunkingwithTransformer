"""Stage 1 pre-check (README.md, criteria fixed before running). Needs cache/ from features.py.
  python stage1.py fit [--pilot]       fit P, G (lambda by CV), concatenation, hand split; 5 folds x 3 seeds -> out/models/*.pt
  python stage1.py evaluate [--pilot]  held-out predictions, criteria 1-4, robot scenes, calibration, figures -> out/
--pilot: 2 seeds, 4 epochs, lambda grid of 2 (a dry run of every step, results meaningless)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; CACHE = HERE / 'cache'
PILOT = '--pilot' in sys.argv
import os
XFORM = os.environ.get('EMPTY_XFORM') == '1'      # touch through ④'s empty-close pattern removal (src/tactile_empty_pattern.py), as ④ sees it
OUT = HERE / (('out_pilot' if PILOT else 'out') + ('_xform' if XFORM else '')); MODELS = OUT / 'models'
sys.path[:0] = [str(ROOT / 'analysis/reaim_diagnosis'), str(ROOT / 'analysis/progress_act'), str(ROOT / 'src')]
MODS = ['image', 'joints', 'torque', 'ltouch', 'rtouch']
GROUPS = ['L_arm', 'R_arm', 'L_grip', 'R_grip']
HS = [5, 10, 20, 40]
ARM = {'L': slice(0, 7), 'R': slice(9, 16)}; WIDTH = {'L': 7, 'R': 16}
SEEDS = [0, 1] if PILOT else [0, 1, 2]
EPOCHS = 4 if PILOT else 40
LAMBDAS = [0.01, 0.1] if PILOT else [0.003, 0.01, 0.03, 0.1, 0.3]
NF = 5
DEV = 'cuda'
torch.set_num_threads(3)


# ------------------------------------------------------------------ data
def xform(S):
    if not XFORM: return S
    from tactile_empty_pattern import EmptyPattern
    return EmptyPattern(ROOT / 'log/tactile_empty_pattern/both.npz').apply(S.astype(np.float64)).astype(np.float32)


def build(z, prev, base):
    """inputs per modality (value at t and its change since t-3) and per-frame arrays."""
    S, img = xform(z['S'].astype(np.float32)), z['img'].astype(np.float32)
    raw = {'image': img, 'joints': S[:, :18], 'torque': S[:, 18:36], 'ltouch': S[:, 126:216] - base[:, 90:], 'rtouch': S[:, 36:126] - base[:, :90]}
    return {m: np.concatenate([v, v - v[prev]], 1) for m, v in raw.items()}


def demo_split(sp):
    z = np.load(CACHE / f'{sp}.npz'); ep, t, S = z['ep'], z['t'], z['S']
    start = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); end = np.r_[start[1:], len(ep)]
    first = start[np.searchsorted(start, np.arange(len(ep)), 'right') - 1]
    prev = np.maximum(np.arange(len(ep)) - 3, first)
    base = np.zeros((len(ep), 180), np.float32)
    St = xform(np.asarray(S, np.float32))
    for a, b in zip(start, end): base[a:b] = St[a:a + 5, 36:216].mean(0)
    X = build(z, prev, base)
    arm, grip = np.zeros((len(ep), 2, 4, 7), np.float32), np.zeros((len(ep), 2, 4), np.float32); now_closed = np.zeros((len(ep), 2), bool)
    for a, b in zip(start, end):
        idx = np.arange(a, b)
        for hi, h in enumerate(HS):
            j = np.minimum(idx + h, b - 1)
            for si, s in enumerate('LR'):
                arm[idx, si, hi] = S[j, ARM[s]] - S[idx, ARM[s]]; grip[idx, si, hi] = S[j, WIDTH[s]] < .025
        for si, s in enumerate('LR'): now_closed[idx, si] = S[idx, WIDTH[s]] < .025
    return dict(X=X, arm=arm, grip=grip, ep=ep, t=t, S=S, names=list(z['names']), now_closed=now_closed, start=start, end=end)


def robot_split():
    z = np.load(CACHE / 'robot.npz'); n = len(z['k']); prev = np.maximum(np.arange(n) - 3, 0)
    base = z['base']
    if XFORM:
        full = np.zeros((len(base), 216), np.float32); full[:, 36:216] = base; base = xform(full)[:, 36:216]
    return dict(X=build(z, prev, base), S=z['S'], **{k: z[k] for k in ('run', 'side', 'close', 'mode', 'k')})


class Norm:
    def __init__(self, X):
        self.mu = {m: X[m].mean(0) for m in MODS}; self.sd = {}
        for m in MODS:
            sd = X[m].std(0); self.sd[m] = np.maximum(sd, 1e-3 * sd.mean() + 1e-8)

    def __call__(self, X):
        return {m: torch.as_tensor((X[m] - self.mu[m]) / self.sd[m], dtype=torch.float32, device=DEV) for m in MODS}


# ------------------------------------------------------------------ models
def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n): layers += [nn.Linear(d, h), nn.GELU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


ARM_OUT, GRIP_OUT = 2 * 4 * 7, 2 * 4


def split_out(y):
    """(..., 2 * ARM_OUT + GRIP_OUT) -> mu (..., 2, 4, 7), logvar, logit (..., 2, 4)."""
    mu, lv, lg = y.split([ARM_OUT, ARM_OUT, GRIP_OUT], -1)
    sh = y.shape[:-1]
    return mu.reshape(*sh, 2, 4, 7), lv.clamp(-8, 6).reshape(*sh, 2, 4, 7), lg.reshape(*sh, 2, 4)


class PNet(nn.Module):
    """one predictor per modality."""
    def __init__(self, dims):
        super().__init__(); self.b = nn.ModuleDict({m: mlp(dims[m], 256, 2 * ARM_OUT + GRIP_OUT) for m in MODS})

    def forward(self, X):
        return split_out(torch.stack([self.b[m](X[m]) for m in MODS], 1))         # mu (B, M, 2, 4, 7) ...


class ConcatNet(nn.Module):
    def __init__(self, dims, arm_mods=MODS, grip_mods=MODS):
        super().__init__(); self.arm_mods, self.grip_mods = list(arm_mods), list(grip_mods)
        self.same = self.arm_mods == self.grip_mods
        self.a = mlp(sum(dims[m] for m in self.arm_mods), 512, 2 * ARM_OUT + GRIP_OUT)
        if not self.same: self.g = mlp(sum(dims[m] for m in self.grip_mods), 512, GRIP_OUT)

    def forward(self, X):
        mu, lv, lg = split_out(self.a(torch.cat([X[m] for m in self.arm_mods], 1)))
        if not self.same: lg = self.g(torch.cat([X[m] for m in self.grip_mods], 1)).reshape(-1, 2, 4)
        return mu, lv, lg


GAMMA, ZETA, BETA = -0.1, 1.1, 2 / 3


class GNet(nn.Module):
    """hard-concrete gate per group x modality (Louizos et al. 2018), from a 16-d summary of every modality."""
    def __init__(self, dims):
        super().__init__()
        self.enc = nn.ModuleDict({m: mlp(dims[m], 256, 128, 1) for m in MODS}); self.summ = nn.ModuleDict({m: nn.Linear(128, 16) for m in MODS})
        self.gate = mlp(16 * len(MODS), 64, len(GROUPS) * len(MODS), 1)
        with torch.no_grad(): self.gate[-1].bias.fill_(2.)          # start with the gates open
        self.heads = nn.ModuleList([mlp(128 * len(MODS), 256, 2 * 28 if g < 2 else 4, 1) for g in range(4)])

    def forward(self, X, sample=None):
        e = torch.stack([F.gelu(self.enc[m](X[m])) for m in MODS], 1)                                   # (B, M, 128)
        la = self.gate(torch.cat([self.summ[m](e[:, i]) for i, m in enumerate(MODS)], 1)).reshape(-1, 4, len(MODS))
        sample = self.training if sample is None else sample
        if sample:
            u = torch.rand_like(la).clamp(1e-6, 1 - 1e-6); s = torch.sigmoid((u.log() - (1 - u).log() + la) / BETA)
        else:
            s = torch.sigmoid(la)
        z = (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)
        self.l0 = torch.sigmoid(la - BETA * np.log(-GAMMA / ZETA)).sum((1, 2)).mean(); self.z = z
        outs = [h((z[:, g, :, None] * e).flatten(1)) for g, h in enumerate(self.heads)]
        mu = torch.stack([o[:, :28].reshape(-1, 4, 7) for o in outs[:2]], 1); lv = torch.stack([o[:, 28:].reshape(-1, 4, 7) for o in outs[:2]], 1).clamp(-8, 6)
        return mu, lv, torch.stack(outs[2:], 1)


def nll(mu, lv, lg, arm, grip):
    """mean Gaussian NLL of the arm changes (z units) + mean Bernoulli NLL of the gripper states; broadcast over a modality axis."""
    return (.5 * (lv + (mu - arm) ** 2 / lv.exp())).mean() + F.binary_cross_entropy_with_logits(lg, grip.expand_as(lg))


def train(kind, dims, X, arm, grip, seed, lam=0.):
    torch.manual_seed(seed); np.random.seed(seed)
    net = {'P': lambda: PNet(dims), 'concat': lambda: ConcatNet(dims), 'G': lambda: GNet(dims),
           'hand': lambda: ConcatNet(dims, ['image', 'joints', 'torque'], MODS)}[kind]().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); n = len(arm); g = torch.Generator(device='cpu').manual_seed(seed)
    for ep in range(EPOCHS):
        net.train()
        for b in torch.randperm(n, generator=g).split(512):
            b = b.to(DEV); xb = {m: X[m][b] for m in MODS}; mu, lv, lg = net(xb)
            a, gr = arm[b], grip[b]
            if kind == 'P': a, gr = a[:, None], gr[:, None]
            loss = nll(mu, lv, lg, a, gr) * (len(MODS) if kind == 'P' else 1) + (lam * net.l0 if kind == 'G' else 0)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def raw(net, X, bs=4096):
    out = [net({m: X[m][a:a + bs] for m in MODS}) + ((net.z,) if isinstance(net, GNet) else ()) for a in range(0, len(X['joints']), bs)]
    return [torch.cat(o) for o in zip(*out)]


# ------------------------------------------------------------------ fusion
def p_fuse(mu, lv, lg, cal, mode='precision'):
    """P members (B, M, ...) -> fused mu, var, logit (z units) and weights (B, 4 groups, M)."""
    var = lv.exp() * cal['scale'][None, :, :, None, None]
    lgc = lg / cal['temp'][None]
    if mode == 'equal':
        wa = torch.full(mu.shape[:1] + (len(MODS), 2), 1 / len(MODS), device=DEV); wg = wa.clone()
    else:
        pa = torch.exp(-var.log().mean((3, 4)))                                   # (B, M, 2)
        p = torch.sigmoid(lgc); pg = 1 / ((p * (1 - p)).mean(-1) + 1e-3)
        wa, wg = pa / pa.sum(1, keepdim=True), pg / pg.sum(1, keepdim=True)
    m = (wa[..., None, None] * mu).sum(1); v = (wa[..., None, None] * (var + mu ** 2)).sum(1) - m ** 2
    lgf = (wg[..., None] * lgc).sum(1)
    return m, v.clamp_min(1e-6), lgf, torch.cat([wa.transpose(1, 2), wg.transpose(1, 2)], 1)


def calibrate(mu, lv, lg, arm, grip):
    """per modality x hand: variance scale (arms) and temperature (grippers) on out-of-fold predictions."""
    scale = ((mu - arm[:, None]) ** 2 / lv.exp()).mean((0, 3, 4))                    # (M, 2)
    temps = torch.logspace(-1, 1, 41, device=DEV); best = torch.zeros(mu.shape[1], 2, device=DEV)
    for i in range(mu.shape[1]):
        for s in range(2):
            l = torch.stack([F.binary_cross_entropy_with_logits(lg[:, i, s] / T, grip[:, s]) for T in temps]); best[i, s] = temps[l.argmin()]
    return dict(scale=scale, temp=best[..., None])


def fused(kind, net, cal, X):
    """-> mu, var (B, 2, 4, 7), logit (B, 2, 4), weights (B, 4, M) or None, for one fold model."""
    if kind in ('P', 'equal'):
        mu, lv, lg = raw(net, X); return p_fuse(mu, lv, lg, cal, 'equal' if kind == 'equal' else 'precision')
    if kind.startswith('alone_'):
        i = MODS.index(kind[6:]); mu, lv, lg = raw(net, X)
        return mu[:, i], lv[:, i].exp() * cal['scale'][i][None, :, None, None], lg[:, i] / cal['temp'][i][None], None
    out = raw(net, X); mu, lv, lg = out[:3]; var = lv.exp() * cal['scale'][None, :, None, None]
    w = None
    if kind == 'G':
        z = out[3]; w = z / z.sum(-1, keepdim=True).clamp_min(1e-6)
        w = torch.where(z.sum(-1, keepdim=True) > 0, w, torch.full_like(w, 1 / len(MODS)))
    return mu, var, lg / cal['temp'][None], w


def ensemble(parts):
    mus, vs, lgs, ws = zip(*parts)
    mu = torch.stack(mus).mean(0); v = torch.stack([v + m ** 2 for v, m in zip(vs, mus)]).mean(0) - mu ** 2
    return mu, v.clamp_min(1e-6), torch.stack(lgs).mean(0), None if ws[0] is None else torch.stack(ws).mean(0)


# ------------------------------------------------------------------ fit
def folds(n_ep):
    perm = np.random.RandomState(0).permutation(n_ep); return [np.sort(perm[f::NF]) for f in range(NF)]


def tensors(d, norm):
    return norm(d['X']), torch.as_tensor(d['arm'] / ASD, device=DEV), torch.as_tensor(d['grip'], device=DEV)


def oof_cal(kind, nets, X, arm, grip, idx):
    """calibration from out-of-fold predictions of the fold models; for concat / hand / G a scale per hand and a temperature per hand."""
    mus, lvs, lgs = [], [], []
    for net, ix in zip(nets, idx):
        sub = {m: X[m][ix] for m in MODS}; o = raw(net, sub); mus.append(o[0]); lvs.append(o[1]); lgs.append(o[2])
    order = torch.as_tensor(np.concatenate(idx), device=DEV); mu, lv, lg = torch.cat(mus), torch.cat(lvs), torch.cat(lgs); a, g = arm[order], grip[order]
    if kind == 'P':
        cal = calibrate(mu, lv, lg, a, g)
        # fused scale on top (reported calibration); the weights do not depend on it
        fm, fv, fl, _ = p_fuse(mu, lv, lg, cal); cal['fused_scale'] = ((fm - a) ** 2 / fv).mean((0, 2, 3))
        return cal
    c = calibrate(mu[:, None], lv[:, None], lg[:, None], a, g); return dict(scale=c['scale'][0], temp=c['temp'][0])


def fit():
    MODELS.mkdir(parents=True, exist_ok=True); tr = demo_split('train'); norm = Norm(tr['X']); X, arm, grip = tensors(tr, norm)
    dims = {m: tr['X'][m].shape[1] for m in MODS}; fl = folds(len(tr['names']))
    idx = [np.flatnonzero(np.isin(tr['ep'], f)) for f in fl]; rest = [np.setdiff1d(np.arange(len(tr['ep'])), i) for i in idx]
    sub = lambda ix: ({m: X[m][ix] for m in MODS}, arm[ix], grip[ix])
    log = []
    # lambda of G: seed 0, out-of-fold loss without the cost
    cv = []
    for lam in LAMBDAS:
        losses = []
        for f in range(NF):
            t0 = time.time(); net = train('G', dims, *sub(rest[f]), seed=0, lam=lam); xv, av, gv = sub(idx[f]); mu, lv, lg, z = raw(net, xv)
            losses.append(float(nll(mu, lv, lg, av, gv))); torch.save(net.state_dict(), MODELS / f'G_lam{lam:g}_s0_f{f}.pt')
            print(f'G lambda {lam:g} fold {f}: oof {losses[-1]:.4f}, open gates {float((z > 0).float().mean()):.2f}, {time.time() - t0:.0f} s', flush=True)
        cv.append(dict(lam=lam, mean=np.mean(losses), se=np.std(losses, ddof=1) / np.sqrt(NF), folds=losses))
    c = pd.DataFrame(cv); best = c['mean'].idxmin(); ok = c[c['mean'] <= c.loc[best, 'mean'] + c.loc[best, 'se']]; lam = float(ok.lam.max())
    c.to_csv(OUT / 'G_lambda_cv.csv', index=False); print(c.to_string(), '\nchosen lambda', lam, flush=True)
    json.dump(dict(lam=lam), open(OUT / 'G_lambda.json', 'w'))
    for seed in SEEDS:
        for kind in ('P', 'concat', 'hand', 'G'):
            nets = []
            for f in range(NF):
                path = MODELS / (f'G_lam{lam:g}_s{seed}_f{f}.pt' if kind == 'G' else f'{kind}_s{seed}_f{f}.pt')
                t0 = time.time()
                if path.is_file():
                    net = {'P': PNet, 'concat': ConcatNet, 'G': GNet}.get(kind, lambda d: ConcatNet(d, ['image', 'joints', 'torque'], MODS))(dims).to(DEV)
                    net.load_state_dict(torch.load(path)); net.eval()
                else:
                    net = train(kind, dims, *sub(rest[f]), seed=seed, lam=lam if kind == 'G' else 0.); torch.save(net.state_dict(), path)
                nets.append(net); print(kind, 'seed', seed, 'fold', f, f'{time.time() - t0:.0f} s', flush=True)
            cal = oof_cal(kind, nets, X, arm, grip, idx)
            torch.save({k: v.cpu() for k, v in cal.items()}, MODELS / f'{kind}_s{seed}_cal.pt')
            log.append(dict(kind=kind, seed=seed, **{k: v.cpu().numpy().round(3).tolist() for k, v in cal.items()}))
    json.dump(log, open(OUT / 'calibration.json', 'w'), indent=1)


def load_models(dims, lam):
    out = {}
    for seed in SEEDS:
        for kind in ('P', 'concat', 'hand', 'G'):
            nets = []
            for f in range(NF):
                path = MODELS / (f'G_lam{lam:g}_s{seed}_f{f}.pt' if kind == 'G' else f'{kind}_s{seed}_f{f}.pt')
                net = {'P': PNet, 'concat': ConcatNet, 'G': GNet}.get(kind, lambda d: ConcatNet(d, ['image', 'joints', 'torque'], MODS))(dims).to(DEV)
                net.load_state_dict(torch.load(path)); nets.append(net.eval())
            cal = {k: v.to(DEV) for k, v in torch.load(MODELS / f'{kind}_s{seed}_cal.pt').items()}
            out[kind, seed] = (nets, cal)
    return out


def predict(models, kind, seed, X):
    base = 'P' if kind in ('equal',) or kind.startswith('alone_') else kind
    nets, cal = models[base, seed]
    return ensemble([fused(kind, n, cal, X) for n in nets])


# ------------------------------------------------------------------ evaluation helpers
def stages(d):
    """per frame and hand: 0 open, 1 transition, 2 firm, 3 other (evaluation only)."""
    import diagnose as D
    st = np.zeros((len(d['ep']), 2), int)
    for a, b in zip(d['start'], d['end']):
        S = d['S'][a:b].astype(np.float64); T = b - a
        for si, s in enumerate('LR'):
            lab = np.zeros(T, int); ev = []
            for k, e, l in D.closes(S, s):
                lab[k:e] = 2 if l == 'grasp' else 3; ev += [k] + ([e] if e < T else [])
            for k in ev: lab[max(0, k - 10):k + 10] = 1
            st[a:b, si] = lab
    return st


def eta2(W, lab):
    tot = ((W - W.mean(0)) ** 2).sum()
    btw = sum((lab == s).sum() * ((W[lab == s].mean(0) - W.mean(0)) ** 2).sum() for s in np.unique(lab))
    return btw / max(tot, 1e-12)


def shifted(lab, d, rng):
    out = lab.copy()
    for a, b in zip(d['start'], d['end']):
        T = b - a; out[a:b] = np.roll(lab[a:b], rng.integers(int(.2 * T), int(.8 * T) + 1))
    return out


def arm_rmse_deg(mu, arm_true, hs=(1, 2)):
    """mean over the given horizon indices and both arms of the RMSE in degrees."""
    err = (mu.cpu().numpy() * ASD - arm_true)[:, :, list(hs)]
    return float(np.rad2deg(np.sqrt((err ** 2).mean((0, 3)))).mean())


def bal_acc_transition(lg, grip, now_closed, hs=(1, 2)):
    p = torch.sigmoid(lg).cpu().numpy(); out = []
    for s in range(2):
        for h in hs:
            tr = grip[:, s, h].astype(bool) != now_closed[:, s]
            if tr.sum() == 0: continue
            y, yh = grip[tr, s, h] > .5, p[tr, s, h] > .5
            out.append(np.mean([(yh[y == c] == c).mean() for c in (True, False) if (y == c).any()]))
    return float(np.mean(out))


def logloss(lg, grip):
    return float(F.binary_cross_entropy_with_logits(lg, torch.as_tensor(grip, device=DEV)))


def evaluate():
    import diagnose as D  # noqa: F401  (stages)
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    tr = demo_split('train'); norm = Norm(tr['X']); dims = {m: tr['X'][m].shape[1] for m in MODS}
    lam = json.load(open(OUT / 'G_lambda.json'))['lam']; models = load_models(dims, lam)
    te, ev = demo_split('test'), demo_split('eval')
    # held-out = test + eval, one table
    off = len(te['names'])
    ho = dict(X={m: np.concatenate([te['X'][m], ev['X'][m]]) for m in MODS}, arm=np.concatenate([te['arm'], ev['arm']]), grip=np.concatenate([te['grip'], ev['grip']]),
              ep=np.concatenate([te['ep'], ev['ep'] + off]), t=np.concatenate([te['t'], ev['t']]), S=np.concatenate([te['S'], ev['S']]), names=te['names'] + ev['names'],
              now_closed=np.concatenate([te['now_closed'], ev['now_closed']]))
    ho['split'] = np.array(['test'] * len(te['names']) + ['eval'] * len(ev['names']))
    ho['start'] = np.r_[te['start'], ev['start'] + len(te['ep'])]; ho['end'] = np.r_[te['end'], ev['end'] + len(te['ep'])]
    folds_ = json.load(open(ROOT / 'analysis/regrasp_folds/folds.json')); regrasp = {n for g in 'AB' for _, n in folds_[g]}
    is_rg = np.array([n in regrasp for n in ho['names']])[ho['ep']]
    Xh = norm(ho['X']); st = stages(ho); rows = []
    kinds = ['P', 'G', 'concat', 'hand', 'equal'] + [f'alone_{m}' for m in MODS]
    pred = {}
    for kind in kinds:
        for seed in SEEDS:
            mu, v, lg, w = predict(models, kind, seed, Xh); pred[kind, seed] = (mu, v, lg, w)
            for sub, msk in (('normal', ~is_rg), ('regrasp', is_rg)):
                m = torch.as_tensor(msk, device=DEV)
                rows.append(dict(kind=kind, seed=seed, subset=sub, arm_rmse_deg_h10_20=arm_rmse_deg(mu[m], ho['arm'][msk]),
                                 **{f'arm_rmse_deg_h{h}': arm_rmse_deg(mu[m], ho['arm'][msk], (i,)) for i, h in enumerate(HS)},
                                 grip_logloss=logloss(lg[m], ho['grip'][msk]), grip_balacc_transition=bal_acc_transition(lg[m], ho['grip'][msk], ho['now_closed'][msk]),
                                 arm_z2=float(((mu[m] - torch.as_tensor(ho['arm'][msk] / ASD, device=DEV)) ** 2 / v[m]).mean())))
    err = pd.DataFrame(rows); err.to_csv(OUT / 'errors.csv', index=False, float_format='%.4f')
    summ = err.groupby(['subset', 'kind'], sort=False)[['arm_rmse_deg_h10_20', 'arm_rmse_deg_h5', 'arm_rmse_deg_h40', 'grip_logloss', 'grip_balacc_transition', 'arm_z2']].mean()
    print(summ.round(3).to_string()); report = ['# Stage 1 results (generated by stage1.py evaluate)', '', '## Prediction error, held-out (3-seed mean)', summ.round(3).to_string()]
    # ---------------- criteria
    verdict = {}
    rng = np.random.default_rng(0)
    null_labs = []
    for _ in range(100 if PILOT else 500):
        null_labs.append(np.stack([shifted(st[:, 0], ho, rng), shifted(st[:, 1], ho, rng)], 1))
    sub_ix = np.random.default_rng(1).choice(len(ho['ep']), min(2000, len(ho['ep'])), replace=False)
    for kind in ('P', 'G'):
        Ws = {seed: pred[kind, seed][3].cpu().numpy() for seed in SEEDS}            # (N, 4, M)
        hand_of = [0, 1, 0, 1]
        c1 = []
        for g in range(4):
            obs = np.mean([eta2(Ws[s][:, g], st[:, hand_of[g]]) for s in SEEDS])
            null = np.array([np.mean([eta2(Ws[s][:, g], nl[:, hand_of[g]]) for s in SEEDS]) for nl in null_labs])
            c1.append(dict(group=GROUPS[g], eta2=obs, null95=float(np.quantile(null, .95)), p=float((null >= obs).mean()), passed=bool(obs > np.quantile(null, .95))))
        diff = [float(np.mean([np.abs(Ws[s][:, a] - Ws[s][:, b]).sum(-1).mean() for s in SEEDS])) for a, b in ((0, 2), (1, 3))]
        c1t = pd.DataFrame(c1); passed1 = c1t.passed.sum() >= 3 and c1t.passed.iloc[2] and c1t.passed.iloc[3] and min(diff) > .1
        # stage means of the weights (descriptive)
        mean_rows = []
        for g in range(4):
            Wm = np.mean([Ws[s][:, g] for s in SEEDS], 0)
            for code, name in enumerate(['open', 'transition', 'firm', 'other']):
                msk = st[:, hand_of[g]] == code
                if msk.any(): mean_rows.append(dict(group=GROUPS[g], stage=name, n=int(msk.sum()), **{m: float(Wm[msk, i].mean()) for i, m in enumerate(MODS)}))
        stage_means = pd.DataFrame(mean_rows); stage_means.to_csv(OUT / f'{kind}_weights_by_stage.csv', index=False, float_format='%.3f')
        # criterion 2
        pairs = [(a, b) for i, a in enumerate(SEEDS) for b in SEEDS[i + 1:]]; c2 = []
        for a, b in pairs:
            rs = [np.corrcoef(Ws[a][:, g, i], Ws[b][:, g, i])[0, 1] for g in range(4) for i in range(len(MODS)) if Ws[a][:, g, i].std() > .02 and Ws[b][:, g, i].std() > .02]
            c2.append(dict(pair=f'{a}-{b}', n_pairs=len(rs), median_r=float(np.median(rs)) if rs else np.nan))
        c2t = pd.DataFrame(c2); passed2 = bool((c2t.median_r >= .7).all())
        # criterion 3: swap test
        eff = np.zeros((len(SEEDS), len(sub_ix), 4, len(MODS))); wsub = np.stack([Ws[s][sub_ix] for s in SEEDS])
        Xs = {m: Xh[m][sub_ix] for m in MODS}; ep_s = ho['ep'][sub_ix]; rng3 = np.random.default_rng(2)
        donor = np.array([rng3.choice(np.flatnonzero(ho['ep'] != e)) for e in ep_s])
        for si, seed in enumerate(SEEDS):
            mu0, _, lg0, _ = predict(models, kind, seed, Xs); p0 = torch.sigmoid(lg0)
            for i, m in enumerate(MODS):
                X2 = dict(Xs); X2[m] = Xh[m][donor]; mu1, _, lg1, _ = predict(models, kind, seed, X2)
                eff[si, :, :2, i] = torch.sqrt(((mu1 - mu0) ** 2).mean((2, 3))).cpu().numpy(); eff[si, :, 2:, i] = (torch.sigmoid(lg1) - p0).abs().mean(-1).cpu().numpy()
        E, Wm = eff.mean(0), wsub.mean(0)
        rho_a = spearmanr(Wm.mean(0).ravel(), E.mean(0).ravel())[0]
        within = []
        for g in range(4):
            for i, m in enumerate(MODS):
                if Wm[:, g, i].std() > .05: within.append(dict(group=GROUPS[g], mod=m, rho=float(spearmanr(Wm[:, g, i], E[:, g, i])[0])))
        wt = pd.DataFrame(within); frac = float((wt.rho > .1).mean()) if len(wt) else np.nan
        passed3 = bool(rho_a >= .6 and frac >= .7)
        pd.DataFrame([dict(group=GROUPS[g], mod=m, weight=float(Wm[:, g, i].mean()), effect=float(E[:, g, i].mean())) for g in range(4) for i, m in enumerate(MODS)]).to_csv(OUT / f'{kind}_swap.csv', index=False, float_format='%.4f')
        # criterion 4
        e = err[(err.subset == 'normal')].groupby('kind')[['arm_rmse_deg_h10_20', 'grip_balacc_transition']].mean()
        passed4 = bool(e.loc[kind, 'arm_rmse_deg_h10_20'] <= 1.05 * e.loc['concat', 'arm_rmse_deg_h10_20'] and e.loc[kind, 'grip_balacc_transition'] >= e.loc['concat', 'grip_balacc_transition'] - .03)
        verdict[kind] = dict(c1=bool(passed1), c2=passed2, c3=passed3, c4=passed4)
        report += [f'\n## {kind}', f'criterion 1 (stage dependence, circular-shift null): {"PASS" if passed1 else "FAIL"}', c1t.round(4).to_string(index=False),
                   f'arm vs gripper weight difference (sum |dw|, L, R hand): {diff[0]:.3f}, {diff[1]:.3f} (needs > 0.1)',
                   'weights by stage (3-seed mean):', stage_means.round(3).to_string(index=False),
                   f'criterion 2 (seed consistency): {"PASS" if passed2 else "FAIL"}', c2t.round(3).to_string(index=False),
                   f'criterion 3 (swap): {"PASS" if passed3 else "FAIL"}; across pairs Spearman {rho_a:.2f} (needs >= 0.6); within pairs rho > 0.1 in {frac:.0%} of {len(wt)} (needs >= 70 %)',
                   wt.round(3).to_string(index=False) if len(wt) else '(no pair with weight sd > 0.05)',
                   f'criterion 4 (not worse than concatenation): {"PASS" if passed4 else "FAIL"}  arm {e.loc[kind, "arm_rmse_deg_h10_20"]:.3f} vs {e.loc["concat", "arm_rmse_deg_h10_20"]:.3f} deg, transition bal. acc. {e.loc[kind, "grip_balacc_transition"]:.3f} vs {e.loc["concat", "grip_balacc_transition"]:.3f}']
    # ---------------- robot scenes
    rb = robot_split(); Xr = norm(rb['X']); keep = rb['k'] >= 6; rrows = []
    for kind in ('P', 'G', 'concat', 'hand', 'equal', 'alone_joints', 'alone_image', 'alone_ltouch', 'alone_rtouch'):
        for seed in SEEDS:
            mu, v, lg, w = predict(models, kind, seed, Xr); p = torch.sigmoid(lg).cpu().numpy(); w = None if w is None else w.cpu().numpy()
            df = pd.DataFrame(dict(run=rb['run'], side=rb['side'], mode=rb['mode'], k=rb['k']))
            si = (df.side == 'R').to_numpy().astype(int)
            df['p_open10'] = 1 - p[np.arange(len(df)), si, 1]; df['p_open20'] = 1 - p[np.arange(len(df)), si, 2]
            if w is not None:
                own = np.where(si == 0, MODS.index('ltouch'), MODS.index('rtouch'))
                df['w_grip_owntouch'] = w[np.arange(len(df)), 2 + si, own]; df['w_grip_image'] = w[np.arange(len(df)), 2 + si, 0]; df['w_grip_joints'] = w[np.arange(len(df)), 2 + si, 1]
                df['w_arm_image'] = w[np.arange(len(df)), si, 0]; df['w_arm_owntouch'] = w[np.arange(len(df)), si, own]
            df = df[keep].groupby(['run', 'side', 'mode']).mean(numeric_only=True).reset_index().assign(kind=kind, seed=seed); rrows.append(df)
    rob = pd.concat(rrows); rob.to_csv(OUT / 'robot_scenes.csv', index=False, float_format='%.4f')
    rs = []
    for (kind, seed), g in rob.groupby(['kind', 'seed'], sort=False):
        pr = g[g['mode'] == 'miss'].merge(g[g['mode'] == 'ctrl'], on=['run', 'side'], suffixes=('_m', '_c'))
        y = np.r_[np.ones(len(pr)), np.zeros(len(pr))]
        r = dict(kind=kind, seed=seed, auc_open20_miss_vs_ctrl=roc_auc_score(y, np.r_[pr.p_open20_m, pr.p_open20_c]) if len(pr) else np.nan,
                 miss_open20_gt05=f"{(pr.p_open20_m > .5).sum()}/{len(pr)}", ctrl_open20_gt05=f"{(pr.p_open20_c > .5).sum()}/{len(pr)}",
                 real_open20_gt05=f"{(g[g['mode'] == 'real'].p_open20 > .5).sum()}/{(g['mode'] == 'real').sum()}", real_p_open20=g[g['mode'] == 'real'].p_open20.mean())
        if 'w_grip_owntouch' in g and g.w_grip_owntouch.notna().any():
            for md in ('miss', 'ctrl', 'real'):
                r[f'w_grip_owntouch_{md}'] = g[g['mode'] == md].w_grip_owntouch.mean(); r[f'w_arm_image_{md}'] = g[g['mode'] == md].w_arm_image.mean()
        rs.append(r)
    rst = pd.DataFrame(rs); rst.to_csv(OUT / 'robot_summary.csv', index=False, float_format='%.3f')
    report += ['\n## Robot scenes, 6-15 steps after the first close (open loop, recorded image / angles / torque)', rst.round(3).to_string(index=False)]
    # ---------------- calibration after a miss (held-out regrasp demos)
    import diagnose as D
    after = np.zeros((len(ho['ep']), 2), bool)
    for a, b in zip(ho['start'], ho['end']):
        if not is_rg[a]: continue
        for si, s in enumerate('LR'):
            for k, e, l in D.closes(ho['S'][a:b].astype(np.float64), s):
                if l != 'grasp': after[a + k:a + min(k + 30, b - a), si] = True
    crow = []
    for kind in ('P', 'G', 'concat', 'hand', 'equal'):
        for seed in SEEDS:
            mu, v, lg, w = pred[kind, seed]; z2 = (((mu - torch.as_tensor(ho['arm'] / ASD, device=DEV)) ** 2 / v).mean((2, 3))).cpu().numpy()
            br = ((torch.sigmoid(lg).cpu().numpy() - ho['grip']) ** 2).mean(-1)
            for si in range(2):
                rgm = is_rg & ~after[:, si]
                crow.append(dict(kind=kind, seed=seed, hand='LR'[si], arm_z2_after_miss=z2[after[:, si], si].mean(), arm_z2_other=z2[rgm, si].mean(),
                                 grip_brier_after_miss=br[after[:, si], si].mean(), grip_brier_other=br[rgm, si].mean(), n_after=int(after[:, si].sum())))
    cal = pd.DataFrame(crow); cal.to_csv(OUT / 'calibration_after_miss.csv', index=False, float_format='%.4f')
    report += ['\n## Calibration after a non-grasp close (held-out regrasp demos, 3 s after; arm z^2 should be ~1 if calibrated)',
               cal.groupby(['kind', 'hand'], sort=False).mean(numeric_only=True).round(3).to_string()]
    report += ['\n## Verdict', json.dumps(verdict, indent=1)]
    (OUT / 'results.md').write_text('\n'.join(report)); json.dump(verdict, open(OUT / 'verdict.json', 'w'), indent=1)
    print('\n'.join(report[-30:]))
    figure(ho, st, pred, is_rg)


def figure(ho, st, pred, is_rg):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9']; shade = {1: '#dddddd', 2: '#c6dbef', 3: '#fdd0a2'}
    eps = [int(ho['ep'][~is_rg][0]), int(ho['ep'][is_rg][0]) if is_rg.any() else None]
    for kind in ('P', 'G'):
        fig, ax = plt.subplots(4, 2, figsize=(12, 9), sharex='col', sharey=True)
        for c, e in enumerate(eps):
            if e is None: continue
            msk = ho['ep'] == e; t = ho['t'][msk] / 10; W = np.mean([pred[kind, s][3].cpu().numpy()[msk] for s in SEEDS], 0)
            for g in range(4):
                a = ax[g, c]; lab = st[msk, g % 2]
                for code, col in shade.items():
                    on = lab == code; edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
                    for s0, s1 in zip(edges[::2], edges[1::2]): a.axvspan(t[s0], t[min(s1, len(t) - 1)], color=col, lw=0)
                for i, m in enumerate(MODS): a.plot(t, W[:, g, i], color=colors[i], lw=1.5, label=m)
                a.set_ylabel(GROUPS[g]); a.set_ylim(0, 1)
            ax[0, c].set_title(('regrasp demo: ' if c else 'held-out demo: ') + ho['names'][e][-30:], fontsize=9); ax[-1, c].set_xlabel('time (s)')
        ax[0, 0].legend(ncol=5, fontsize=8, loc='upper left')
        fig.suptitle(f'{kind}: weight per modality (3-seed mean). shading = stage of the own hand (evaluation only): grey transition, blue firm hold, orange non-grasp close', fontsize=9)
        fig.tight_layout(); fig.savefig(OUT / f'{kind}_weights_example.png', dpi=110); plt.close(fig)


ASD = None
if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    _tr = demo_split('train'); ASD = _tr['arm'].reshape(len(_tr['arm']), 2, 4, 7).std(0) + 1e-6; del _tr       # (2, 4, 7) rad
    {'fit': fit, 'evaluate': evaluate}[sys.argv[1]]()
