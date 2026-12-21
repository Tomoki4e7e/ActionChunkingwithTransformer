"""Can the touch prediction error be used during the WHOLE motion, without a window after the close? Compared: what the prediction of the present touch may see.
  now        image + joint now (the version reported so far)          hist L   + the touch and torque of L s ago (level of this grasp is known)
5 Hz features, 95 train demos, 5 folds. One threshold per signal: 99 % of the train demos never cross it for 0.6 s at ANY time of the demo."""
import sys, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as T
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from segment_free import FEAT
import importlib.util; sp = importlib.util.spec_from_file_location('ev', HERE.parent / 'progress_encoder/evaluate.py'); ev = importlib.util.module_from_spec(sp); sp.loader.exec_module(ev)
import pandas as pd
from segment import holds
E, kind = ev.E, ev.kind; torch.set_num_threads(3); n = np.array([len(e['t']) for e in E]); ep = np.repeat(np.arange(len(E)), n); s0 = np.r_[0, np.cumsum(n)]; tr = kind == 'train'; fr = tr[ep]
TN = np.concatenate([np.stack([np.log(.1 + np.linalg.norm(e['touch'][:, c], axis=1)) for c in (slice(0, 90), slice(90, 180))], 1) for e in E]).astype(np.float32)
im = np.concatenate([e['image'] for e in E]); mu = im[fr].mean(0); im = (im - mu) @ np.linalg.svd(im[fr][::4] - mu, full_matrices=False)[2][:64].T; J, Q = np.concatenate([e['joint'] for e in E]), np.concatenate([e['torque'] for e in E]); lag = lambda L: np.maximum(np.arange(len(ep)) - L, s0[ep])
def cuda(x): a, b = x[fr].mean(0), x[fr].std(0) + 1e-3; return torch.tensor(np.clip((x - a) / b, -6, 6), dtype=torch.float32, device='cuda')
base = np.concatenate([im, J, J - J[lag(3)]], 1); fold = np.full(len(E), -1); ids = np.flatnonzero(tr); fold[np.random.default_rng(0).permutation(ids)] = np.arange(len(ids)) % 5; inn = fold[ep] >= 0; Y = torch.tensor(TN, device='cuda')
c = pd.read_csv(HERE.parent / 'progress_encoder/closes.csv'); c['first'] = ~c.duplicated(['i', 'h']); H = [holds(e) for e in E]
run3 = lambda x: np.min(np.lib.stride_tricks.sliding_window_view(x, 3), 1).max() if len(x) >= 3 else -9.
def score(name, g):      # g: (frames, 2 hands), positive = less touch than expected
    top = np.array([max(run3(g[s0[i]:s0[i + 1], h]) for h in (0, 1)) for i in np.flatnonzero(tr)]); th = np.quantile(top, .95); out = [f'{name:10s} th {th:.1f}']
    for l, q in (('robot miss 1st', (c.kind == 'real') & (c.label == 'empty') & c['first']), ('later', (c.kind == 'real') & (c.label == 'empty') & ~c['first']), ('retry miss', (c.kind == 'retry') & (c.label == 'empty'))): out.append(f"{l} {sum(run3(g[s0[r.i] + r.q:s0[r.i] + r.o, r.h]) > th for r in c[q].itertuples())}/{q.sum()}")
    for k in ('normal', 'retry', 'real'):
        S = [(i, h, a, b) for i in np.flatnonzero(kind == k) for h in (0, 1) for a, b in ev.segs(H[i][:, h].astype(int), 1) if b - a >= 5]; mid = [(i, h, a + 3, b - 5) for i, h, a, b in S if b - a >= 12]; out.append(f"held {k}, without the first 0.6 s and last 1 s: fires {sum(run3(g[s0[i] + a:s0[i] + b, h]) > th for i, h, a, b in mid)}/{len(mid)}"); out.append(f"held {k}: fires {sum(run3(g[s0[i] + a:s0[i] + b, h]) > th for i, h, a, b in S)}/{len(S)}, frames {np.mean(np.concatenate([g[s0[i] + a:s0[i] + b, h] > th for i, h, a, b in S])):.1%}")
    out.append(f"normal demos firing anywhere {sum(max(run3(g[s0[i]:s0[i + 1], h]) for h in (0, 1)) > th for i in np.flatnonzero(kind == 'normal'))}/22"); print('\n    '.join(out), flush=True)
for name, L in (('now', None), ('now+torque', -1), ('hist 1', 5), ('hist 2', 10), ('hist 2+torque', -10)):
    B = base if L is None or L > 0 else np.concatenate([base, Q, Q - Q[lag(3)]], 1); L = None if L in (None, -1) else abs(L)
    x = cuda(B if L is None else np.concatenate([B, TN[lag(L)], Q[lag(L)], J[lag(L)][:, [7, 16]]], 1)); M, S = [], []
    for k in range(5):
        torch.manual_seed(k); rng = np.random.default_rng(k); rows = np.flatnonzero(fr & (fold[ep] != k)); net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(), torch.nn.Dropout(.3), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4)).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        for _ in range(1500): i = torch.tensor(rng.choice(rows, 512), device='cuda'); o = net(x[i] + .1 * torch.randn_like(x[i])); loss = T.gaussian_nll_loss(o[:, :2], Y[i], o[:, 2:].clamp(-4, 3).exp()); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): o = net(x); M.append(o[:, :2].cpu().numpy()); S.append((o[:, 2:].clamp(-4, 3) / 2).exp().cpu().numpy())
    f = lambda v: (lambda v, r: (r.__setitem__(inn, v[fold[ep][inn], np.flatnonzero(inn)]), r)[1])(np.stack(v), np.stack(v).mean(0)); m, s = f(M), f(S); score(name, (m - TN) / s); score(name + ' raw', m - TN); np.savez(HERE / 'out' / f'forecast_{name.replace(" ", "")}.npz', m=m, s=s, obs=TN)
