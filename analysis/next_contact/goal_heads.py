"""Goal heads for model ⑪ (only after the next-contact check is 'usable').
Same labels and inputs as probe.py (selected image representation of the frozen ④ features + both arm poses + which hand; never the
gripper width or the touch), now as small torch heads that also predict v = 'this hand has a goal now' (open, and a later firm contact
exists). Trained on the 100 training demos only:
  * 5 cross-fitting folds by episode: head k is trained without fold k and gives the out-of-fold goal of fold k's samples in ⑪'s training
  * one head on all 100 demos, used at evaluation
Weight decay chosen by the same episode-wise CV inside the 100 demos.
  python goal_heads.py <④ checkpoint> <representation> <out folder>"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'analysis/reaim_diagnosis'), str(ROOT / 'src')]
import probe as P
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
POSE = [*range(7), *range(9, 16)]


class Head(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.register_buffer('mu', torch.zeros(dim)); self.register_buffer('sd', torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 8))

    def forward(self, x):
        """x (N, dim) -> dq (N, 7) rad, v logit (N,)."""
        y = self.net((x - self.mu) / self.sd)
        return y[:, :7], y[:, 7]


def train_head(x, dq, has, wd, seed, epochs=60):
    torch.manual_seed(seed); dev = x.device; h = Head(x.shape[1]).to(dev)
    h.mu.copy_(x.mean(0)); h.sd.copy_(x.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=wd); n = len(x)
    for _ in range(epochs):
        for b in torch.randperm(n, device=dev).split(512):
            d, v = h(x[b]); m = has[b]
            loss = ((d - dq[b]) ** 2).sum(1)[m].sum() / m.sum().clamp_min(1) + nn.functional.binary_cross_entropy_with_logits(v, m.float())
            opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


def main(ckpt, rep, out):
    import diagnose as D
    torch.set_num_threads(3); p = D.policy(ckpt); rows = []
    names = [e['episode'] for e in csv.DictReader((DATA / 'train' / 'episodes.csv').open())]
    for split, ep, side, T, c in D.demo_regrasps(('train',)):
        e = D.episode(split, ep); S = e['S'].astype(np.float64); g, _ = P.labels(S, side, D); ts = np.arange(0, T, 2)
        f = P.image_features(p, [e['img'](int(t)) for t in ts]); img = np.concatenate([f[k].astype(np.float32) for k in rep.split('+')], 1)
        hand = np.tile([side == 'L', side == 'R'], (len(ts), 1))
        x = np.concatenate([img, S[ts][:, POSE], hand], 1).astype(np.float32); has = g[ts] >= 0
        dq = np.where(has[:, None], S[np.maximum(g[ts], 0)][:, D.ARM[side]] - S[ts][:, D.ARM[side]], 0)
        rows.append((names.index(ep), x, dq.astype(np.float32), has))
    rng = np.random.default_rng(0); fold = {i: int(k) for i, k in zip(rng.permutation(len(names)), np.arange(len(names)) % 5)}
    dev = 'cuda'; cat = lambda sel, j: torch.as_tensor(np.concatenate([r[j] for r in rows if sel(r[0])]), device=dev)
    def data(sel): return cat(sel, 1), cat(sel, 2), cat(sel, 3).bool()
    cv = {}
    for wd in (1e-4, 1e-2, 1e-1):
        err = []
        for k in range(5):
            h = train_head(*data(lambda i: fold[i] != k), wd, 0); x, dq, has = data(lambda i: fold[i] == k)
            with torch.no_grad(): d, v = h(x)
            err.append(float(((d - dq) ** 2).sum(1)[has].mean().sqrt()))
        cv[wd] = float(np.mean(err))
    wd = min(cv, key=cv.get); print('CV rmse (rad) by weight decay', cv, '-> chosen', wd)
    heads = {f'fold{k}': train_head(*data(lambda i: fold[i] != k), wd, 0).state_dict() for k in range(5)}
    heads['full'] = train_head(*data(lambda i: True), wd, 0).state_dict()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(heads=heads, fold={names[i]: k for i, k in fold.items()}, rep=rep, src_ckpt=str(Path(ckpt).resolve()), weight_decay=wd, cv=cv,
                    dim=int(rows[0][1].shape[1]), pose=POSE), out / 'goal_heads.pt')
    print('saved', out / 'goal_heads.pt')


if __name__ == '__main__':
    main(*sys.argv[1:4])
