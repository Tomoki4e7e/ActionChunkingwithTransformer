"""Small progress networks on the 95 train demonstrations with one close per hand (5 folds by episode; no clock input).
One encoder per modality -> concat -> stage logits (0..3) and one progress score per stage 0, 1, 2.
Progress loss: rank = -log sigmoid(score(later) - score(earlier)), pairs of the same episode and stage (Rank2Reward style); scores are then
scaled to 0..1 by the median score at the first / last frame of the stage on the fold's training episodes.
               frac = regression on the share of the joint path of the stage (the label of the earlier pilot).
Whole modalities are dropped at random (p = 0.25) in training. Out-of-fold output for train; mean of the 5 nets for all other episodes.
  python train.py -> pred/<variant>.npz"""
import resource, sys, time
import numpy as np, torch
from segment import HERE, load, multi, stages
MOD = ('image', 'joint', 'torque', 'touch')
VARIANTS = {'rank_all': (MOD, 'rank'), 'frac_all': (MOD, 'frac'), 'rank_no_image': (MOD[1:], 'rank'), 'rank_no_touch': (MOD[:3], 'rank'), 'rank_no_torque': (('image', 'joint', 'touch'), 'rank'), 'rank_no_joint': (('image', 'torque', 'touch'), 'rank'),
            **{f'rank_{m}': ((m,), 'rank') for m in MOD}}

class Net(torch.nn.Module):
    def __init__(self, sizes):
        super().__init__(); self.enc = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(n, 64), torch.nn.LayerNorm(64), torch.nn.ReLU(), torch.nn.Dropout(.3)) for n in sizes)
        self.head = torch.nn.Sequential(torch.nn.Linear(64 * len(sizes), 128), torch.nn.ReLU(), torch.nn.Dropout(.3), torch.nn.Linear(128, 7))
    def forward(self, xs, keep=None):
        h = [f(x) for f, x in zip(self.enc, xs)]
        if keep is not None: h = [a * keep[:, i:i + 1] for i, a in enumerate(h)]
        return self.head(torch.cat(h, 1))

if __name__ == '__main__':
    torch.set_num_threads(4); start = time.time(); E = [load(p) for p in sorted((HERE / 'feat').glob('*.npz'))]
    ep = np.concatenate([np.full(len(e['t']), i) for i, e in enumerate(E)]); st = np.concatenate([stages(e)[0] for e in E]); use = np.array([e['src'] == 'demo_train' and not multi(e) for e in E])
    X = {m: np.concatenate([np.arcsinh(e[m]) if m == 'touch' else e[m] for e in E]) for m in MOD}
    frac = np.zeros(len(ep), np.float32)
    for i, e in enumerate(E):
        r = np.flatnonzero(ep == i); path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e['joint'][:, np.r_[0:7, 9:16]], axis=0), axis=1))]
        for s in range(3):
            q = np.flatnonzero(st[r] == s)
            if len(q) > 1: frac[r[q]] = (path[q] - path[q[0]]) / max(path[q[-1]] - path[q[0]], 1e-6)
    tr = use[ep]; mu, _, V = (lambda a: (a.mean(0), *np.linalg.svd(a - a.mean(0), full_matrices=False)[1:]))(X['image'][tr][::4].astype(np.float32)); X['image'] = (X['image'] - mu) @ V[:64].T
    for m in MOD: a, b = X[m][tr].mean(0), X[m][tr].std(0) + 1e-3; X[m] = torch.tensor(np.clip((X[m] - a) / b, -6, 6), dtype=torch.float32, device='cuda')
    fold = np.full(len(E), -1); ids = np.flatnonzero(use); fold[np.random.default_rng(0).permutation(ids)] = np.arange(len(ids)) % 5; Y, F = torch.tensor(st, device='cuda'), torch.tensor(frac, device='cuda'); (HERE / 'pred').mkdir(exist_ok=True)
    for name, (mods, loss_kind) in VARIANTS.items():
        if (HERE / 'pred' / f'{name}.npz').is_file(): continue
        outs = {'full': [], 'blind': []}
        for k in range(5):
            torch.manual_seed(k); rng = np.random.default_rng(k); inside = np.isin(fold, [j for j in range(5) if j != k]); rows = np.flatnonzero(inside[ep]); xs = [X[m] for m in mods]
            groups = [g for i in np.flatnonzero(inside) for s in range(3) if len(g := np.flatnonzero((ep == i) & (st == s))) > 2]; size = np.array([len(g) for g in groups]); start_ = np.array([g[0] for g in groups]); gs = np.array([st[g[0]] for g in groups])
            net = Net([x.shape[1] for x in xs]).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            for _ in range(1000):
                g = rng.integers(len(groups), size=256); a, b = rng.integers(size[g]), rng.integers(size[g]); lo, hi = np.minimum(a, b), np.maximum(a, b); ok = hi > lo; i = torch.tensor(np.r_[start_[g] + lo, start_[g] + hi, rng.choice(rows, 256)], device='cuda')
                keep = (torch.rand(len(i), len(mods), device='cuda') > .25).float() if len(mods) > 1 else None
                if keep is not None: keep[:256] = keep[256:512]
                out = net([x[i] + .1 * torch.randn_like(x[i]) for x in xs], keep); s_ = torch.tensor(gs[g], device='cuda'); p = [out[c:c + 256, 4:].gather(1, s_[:, None])[:, 0] for c in (0, 256)]; w = torch.tensor(ok, device='cuda').float()
                prog = -(torch.nn.functional.logsigmoid(p[1] - p[0]) * w).sum() / w.sum() + 1e-3 * (p[0] ** 2 + p[1] ** 2).mean() if loss_kind == 'rank' else 5 * (torch.nn.functional.smooth_l1_loss(p[0], F[i[:256]], beta=.1) + torch.nn.functional.smooth_l1_loss(p[1], F[i[256:512]], beta=.1))
                loss = prog + torch.nn.functional.cross_entropy(out[512:, :4], Y[i[512:]]); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                for kind in outs:
                    keep = None if kind == 'full' or 'image' not in mods or len(mods) == 1 else torch.tensor([[float(m != 'image') for m in mods]], device='cuda').expand(len(ep), -1)
                    out = net(xs, keep); p = out[:, 4:].cpu().numpy()
                    if loss_kind == 'rank':
                        for s in range(3):
                            q = [g for g, v in zip(groups, gs) if v == s]; a, b = np.median(p[[g[0] for g in q], s]), np.median(p[[g[-1] for g in q], s]); p[:, s] = (p[:, s] - a) / (b - a)
                    outs[kind].append(np.concatenate([out[:, :4].softmax(1).cpu().numpy(), p], 1))
        res = {}
        for kind, o in outs.items():
            o = np.stack(o); r = o.mean(0); inn = fold[ep] >= 0; r[inn] = o[fold[ep][inn], np.flatnonzero(inn)]; res[kind] = r.astype(np.float32)
        np.savez(HERE / 'pred' / f'{name}.npz', **res); print(name, round(time.time() - start), 's', flush=True)
    np.savez(HERE / 'pred/index.npz', ep=ep, names=np.array([e['src'] + '__' + e['name'] for e in E]), used=use); print('peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
