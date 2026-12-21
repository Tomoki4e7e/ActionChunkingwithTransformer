"""Online (causal) progress model on the learned stages of segment_free.py. python train.py <variant> ; variants:
  free     stages: all modalities, K = 6 (largest K whose boundaries stay the same, >= 0.9, across seeds)   no contact label
  contact7 stages: torque + touch only, K = 7                                                               no contact label, but the modality choice is ours
  weak     fallback: contact-event stages of progress_encoder/segment.py, K = 4                             contact labels
Each modality token has its own stage head and within-stage progress head -> P_m = sum_k z_mk (k + s_mk) / K.
A gate estimates the stage, K stage queries attend over the modality tokens, the attention mixes the modality stage logits and progresses.
Loss: stage cross-entropy (gate, mixed, each modality) + ranking inside the learned stage (mixed, each modality). Modalities dropped with p = .3.
5 folds x 2 seeds; out-of-fold for train, mean of the folds elsewhere. Regrasp demonstrations are never used."""
import sys, time, resource
import numpy as np, torch
from torch.nn import functional as T
from segment_free import HERE, MOD, Model, cut, data
from segment import stages
D = 64; L = torch.nn.Linear
class Net(torch.nn.Module):
    def __init__(s, sizes, K):
        super().__init__(); s.K, M = K, len(sizes); s.enc = torch.nn.ModuleList(torch.nn.Sequential(L(n, D), torch.nn.LayerNorm(D), torch.nn.ReLU(), torch.nn.Dropout(.3), L(D, D), torch.nn.ReLU()) for n in sizes)
        s.gate = torch.nn.Sequential(L(D * M, 128), torch.nn.ReLU(), torch.nn.Dropout(.3), L(128, K)); s.Q = torch.nn.Parameter(torch.randn(K, D)); s.key = L(D, D); s.emb = torch.nn.Parameter(torch.randn(M, D) * .1); s.st = torch.nn.ModuleList(L(D, K) for _ in sizes); s.pr = torch.nn.ModuleList(L(D, K) for _ in sizes)
    def forward(s, xs, keep):
        h = torch.stack([f(x) for f, x in zip(s.enc, xs)], 1); g = s.gate((h * keep[..., None]).flatten(1)); A = torch.einsum('kd,bmd->bkm', s.Q, s.key(h + s.emb)) / D ** .5; A = A.masked_fill(keep[:, None] == 0, -1e4).softmax(2); a = (g.softmax(1)[..., None] * A).sum(1)
        lm, sm = torch.stack([f(h[:, i]) for i, f in enumerate(s.st)], 1), torch.stack([f(h[:, i]) for i, f in enumerate(s.pr)], 1); return g, a, (a[..., None] * lm).sum(1), (a[..., None] * sm).sum(1), lm, sm
if __name__ == '__main__':
    v = sys.argv[1]; torch.set_num_threads(3); t0 = time.time(); E, tr, te, F = data(); n = np.array([len(e['t']) for e in E]); ep = np.repeat(np.arange(len(E)), n); s0 = np.r_[0, np.cumsum(n)]
    if v == 'weak': K, lab = 4, [stages(e)[0] for e in E]
    else:
        K, mods = (6, MOD) if v == 'free' else (7, ('torque', 'touch')); X = [np.concatenate([F[m][i] for m in mods], 1) for i in range(len(E))]; M = Model(K, 'level').fit([X[i] for i in np.flatnonzero(tr)], 0); lab = [np.searchsorted(cut(M.ll(x)), np.arange(len(x)), side='right') for x in X]
    Y = torch.tensor(np.concatenate(lab), device='cuda'); y = np.concatenate(lab); fr = tr[ep]; back = np.maximum(np.arange(len(ep)) - 3, s0[ep]); xs = []
    for m in MOD:
        x = np.concatenate([np.arcsinh(e[m]) if m == 'touch' else e[m] for e in E])
        if m == 'image': mu = x[fr].mean(0); x = (x - mu) @ np.linalg.svd(x[fr][::4] - mu, full_matrices=False)[2][:64].T
        x = np.concatenate([x, x - x[back]], 1); a, b = x[fr].mean(0), x[fr].std(0) + 1e-3; xs.append(torch.tensor(np.clip((x - a) / b, -6, 6), dtype=torch.float32, device='cuda'))
    fold = np.full(len(E), -1); ids = np.flatnonzero(tr); fold[np.random.default_rng(0).permutation(ids)] = np.arange(len(ids)) % 5; inn = fold[ep] >= 0; res = {'y': y, 'ep': ep}
    for seed in range(2):
        outs = {'full': [], 'blind': []}
        for k in range(5):
            torch.manual_seed(100 * seed + k); rng = np.random.default_rng(100 * seed + k); T_ = np.flatnonzero(tr & (fold != k)); rows = np.flatnonzero(np.isin(ep, T_)); G = [g for i in T_ for q in range(K) if len(g := s0[i] + np.flatnonzero(lab[i] == q)) > 2]; ln, st, q_ = np.array([len(g) for g in G]), np.array([g[0] for g in G]), np.array([y[g[0]] for g in G])
            net = Net([x.shape[1] for x in xs], K).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            for _ in range(1000):
                g = rng.integers(len(G), size=256); a, b = np.sort(rng.integers(ln[g], size=(2, 256)), 0); w = torch.tensor(b > a, device='cuda').float(); i = torch.tensor(np.r_[st[g] + a, st[g] + b, rng.choice(rows, 256)], device='cuda'); keep = (torch.rand(512, 4, device='cuda') > .3).float(); keep[keep.sum(1) == 0] = 1; keep = torch.cat([keep[:256], keep])
                gt, _, lo, sc, lm, sm = net([x[i] + .1 * torch.randn_like(x[i]) for x in xs], keep); j = torch.tensor(q_[g], device='cuda'); d = (sc[256:512] - sc[:256]).gather(1, j[:, None])[:, 0]; dm = (sm[256:512] - sm[:256]).gather(2, j[:, None, None].expand(-1, 4, 1))[..., 0]
                loss = T.cross_entropy(gt, Y[i]) + T.cross_entropy(lo, Y[i]) + T.cross_entropy(lm.flatten(0, 1), Y[i].repeat_interleave(4)) - (T.logsigmoid(d) * w).sum() / w.sum() - (T.logsigmoid(dm) * w[:, None]).sum() / w.sum() / 4 + 1e-3 * (sm ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); first, last = [torch.tensor(np.array([g[z] for g in G]), device='cuda') for z in (0, -1)]
            with torch.no_grad():
                for kd in outs:
                    keep = torch.ones(len(ep), 4, device='cuda'); keep[:, 0] = float(kd == 'full'); g_, a_, lo, sc, lm, sm = net(xs, keep); al = torch.cat([sc[:, None], sm], 1); zz = torch.cat([lo[:, None], lm], 1).softmax(2)
                    for q in range(K):        # score at the first / last frame of the stage -> 0 / 1
                        u = torch.tensor(q_ == q, device='cuda'); lo_, hi_ = al[first[u], :, q].median(0)[0], al[last[u], :, q].median(0)[0]; al[:, :, q] = ((al[:, :, q] - lo_) / (hi_ - lo_).clamp(min=.1)).clamp(0, 1)
                    P = (zz * (torch.arange(K, device='cuda') + al)).sum(2) / K; outs[kd].append((P.cpu().numpy(), zz[:, 0].cpu().numpy(), a_.cpu().numpy()))
        for kd, o in outs.items():
            for nm, z in zip(('P', 'z', 'a'), zip(*o)): z = np.stack(z); r = z.mean(0); r[inn] = z[fold[ep][inn], np.flatnonzero(inn)]; res[f'{nm}_{kd}_{seed}'] = r.astype(np.float16)
    np.savez(HERE / f'out/{v}.npz', **res); print(v, round(time.time() - t0), 's, peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB', flush=True)
