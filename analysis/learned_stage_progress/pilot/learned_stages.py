"""Pilot: can the stages themselves be learned, with stage-dependent cross-attention over the modalities? Same 95 train demos, folds and features as train.py.
Per modality token (value now + change over 0.6 s) -> stage distribution z over K learned stages -> query = z*Q -> attention over the 4 modality tokens.
Progress P = sum_k z_k (k + sigmoid(stage score)) / K, trained by order inside the whole episode (later > earlier); stages are kept sharp and all in use.
  order    nothing else (no contact label)         predict  + stage-specific linear prediction of touch / torque / joint 1 s ahead (no contact label)
  label    the contact stages of segment.py as targets (K = 4)
Whole modalities are dropped (p = .25). `expect`: a separate net predicts the present log touch norm of each hand (mean, variance) from image + joint only;
the miss signal is (expected - observed) / sigma of the closed hand.  No hand-made contact threshold in order / predict / expect."""
import resource, sys, time
import sys; sys.path.insert(0, '../../progress_encoder')
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as T
from segment import HERE, load, multi, stages
MOD = ('image', 'joint', 'torque', 'touch'); D = 64
class Net(torch.nn.Module):
    def __init__(s, sizes, K, ny):
        super().__init__(); s.K = K; L = torch.nn.Linear
        s.enc = torch.nn.ModuleList(torch.nn.Sequential(L(n, D), torch.nn.LayerNorm(D), torch.nn.ReLU(), torch.nn.Dropout(.3), L(D, D)) for n in sizes)
        s.stage = torch.nn.Sequential(L(D * len(sizes), 128), torch.nn.ReLU(), torch.nn.Dropout(.3), L(128, K)); s.Q = torch.nn.Parameter(torch.randn(K, D)); s.key, s.val, s.score = L(D, D), L(D, D), L(D, K); s.pred = L(D, K * ny)
    def forward(s, xs, keep):
        h = torch.stack([f(x) for f, x in zip(s.enc, xs)], 1); z = s.stage((h * keep[..., None]).flatten(1)).softmax(1)
        a = torch.einsum('bmd,bd->bm', s.key(h), z @ s.Q) / D ** .5; a = a.masked_fill(keep == 0, -1e4).softmax(1); f = (a[..., None] * s.val(h)).sum(1)
        P = (z * (torch.arange(s.K, device=z.device) + s.score(f).sigmoid())).sum(1) / s.K; return z, a, P, (s.pred(f).view(len(z), s.K, -1) * z[..., None]).sum(1)
if __name__ == '__main__':
    torch.set_num_threads(4); t0 = time.time(); E = [load(p) for p in sorted((HERE / 'feat').glob('*.npz'))]; n = np.array([len(e['t']) for e in E]); ep = np.repeat(np.arange(len(E)), n); s0 = np.r_[0, np.cumsum(n)]; use = np.array([e['src'] == 'demo_train' and not multi(e) for e in E]); tr = use[ep]
    st = torch.tensor(np.concatenate([stages(e)[0] for e in E]), device='cuda'); X = {m: np.concatenate([np.arcsinh(e[m]) if m == 'touch' else e[m] for e in E]) for m in MOD}; TN = np.concatenate([np.stack([np.log(.1 + np.linalg.norm(e['touch'][:, c], axis=1)) for c in (slice(0, 90), slice(90, 180))], 1) for e in E]).astype(np.float32)
    mu = X['image'][tr].mean(0); V = np.linalg.svd(X['image'][tr][::4] - mu, full_matrices=False)[2]; X['image'] = (X['image'] - mu) @ V[:64].T; back = np.maximum(np.arange(len(ep)) - 3, s0[ep]); ahead = np.minimum(np.arange(len(ep)) + 5, s0[ep + 1] - 1)
    for m in MOD:
        x = np.concatenate([X[m], X[m] - X[m][back]], 1); a, b = x[tr].mean(0), x[tr].std(0) + 1e-3; X[m] = torch.tensor(np.clip((x - a) / b, -6, 6), dtype=torch.float32, device='cuda')
    TNt = torch.tensor(TN, device='cuda'); Y = torch.cat([X['joint'][:, :18], X['torque'][:, :18], TNt - TNt[torch.tensor(tr, device='cuda')].mean(0)], 1)[torch.tensor(ahead, device='cuda')]
    fold = np.full(len(E), -1); ids = np.flatnonzero(use); fold[np.random.default_rng(0).permutation(ids)] = np.arange(len(ids)) % 5; inn = fold[ep] >= 0; row = np.flatnonzero(inn); full = torch.ones(len(ep), 4, device='cuda'); xs = [X[m] for m in MOD]
    for name, K in (('order', 4), ('predict', 4), ('predict', 6), ('label', 4)):
        Z, A, PP = [], [], []
        for k in range(5):
            torch.manual_seed(k); rng = np.random.default_rng(k); tt = np.flatnonzero(use & (fold != k)); net = Net([x.shape[1] for x in xs], K, Y.shape[1]).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            for it in range(1500):
                e = rng.choice(tt, 256); a, b = np.sort(rng.integers(n[e], size=(2, 256)), 0); i = torch.tensor(np.r_[s0[e] + a, s0[e] + b], device='cuda'); w = torch.tensor(b - a >= 2, device='cuda').float(); keep = (torch.rand(256, 4, device='cuda') > .25).float(); keep[keep.sum(1) == 0] = 1; keep = keep.repeat(2, 1)
                z, _, P, y = net([x[i] + .1 * torch.randn_like(x[i]) for x in xs], keep); loss = -(T.logsigmoid(10 * (P[256:] - P[:256])) * w).sum() / w.sum(); m = z.mean(0)
                if name == 'label': loss = loss + T.nll_loss((z + 1e-6).log(), st[i])
                else: loss = loss + .1 * -(z * (z + 1e-6).log()).sum(1).mean() + .5 * (m * (m + 1e-6).log()).sum()
                if name == 'predict': loss = loss + T.smooth_l1_loss(y, Y[i])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): z, a, P, _ = net(xs, full)
            Z.append(z.cpu().numpy()); A.append(a.cpu().numpy()); PP.append(P.cpu().numpy())
        np.savez(Path('pred_learned') / f'{name}{K}.npz', z=np.stack(Z).astype(np.float16), a=np.stack(A).astype(np.float16), P=np.stack(PP)); print(name, K, round(time.time() - t0), 's', flush=True)
    M, S = [], []
    for k in range(5):
        torch.manual_seed(k); rng = np.random.default_rng(k); rows = np.flatnonzero(use[ep] & (fold[ep] != k)); x = torch.cat(xs[:2], 1); net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(), torch.nn.Dropout(.3), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4)).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        for it in range(1500):
            i = torch.tensor(rng.choice(rows, 512), device='cuda'); o = net(x[i] + .1 * torch.randn_like(x[i])); loss = T.gaussian_nll_loss(o[:, :2], TNt[i], (o[:, 2:].clamp(-4, 3)).exp()); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): o = net(x); M.append(o[:, :2].cpu().numpy()); S.append((o[:, 2:].clamp(-4, 3) / 2).exp().cpu().numpy())
    np.savez(Path('pred_learned') / 'expect.npz', mean=np.stack(M), sd=np.stack(S), obs=TN); np.savez(Path('pred_learned') / 'index.npz', ep=ep, fold=fold, st=st.cpu().numpy()); print('done', round(time.time() - t0), 's peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
