"""Second design, tried after the pooled one failed: one progress expert per modality (event label), fused as mean / min, and the gap
motion - touch (motion says "past the contact", touch does not). See progress.py.

Task-independent progress from the current multimodal observation (no clock input), trained on the 94 train demonstrations with one
close per hand. Label = contact events, not time: event count + share of the joint path travelled to the next event
(0-1 to the 1st contact, 1-2 to the 2nd, 2-3 to the release). Compared with a time label (t/T). 3 seeds, small MLP.
Tests: held-out demonstrations (error), empty vs firm closes in the human retries (eval/test) and on the robot, false drops while pulling."""
import csv
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent; import sys; sys.path.insert(0, str(ROOT / 'src'))
from reach_set_eval import contact_label
z = np.load(HERE / 'feat.npz'); src, name, t = z['src'], z['name'], z['t']; img, low = z['image'].astype(np.float32), z['low']
D = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; PAT = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
SIDE = {'L': (slice(126, 216), 7, 'left'), 'R': (slice(36, 126), 16, 'right')}; lab, tim, single, closes = np.full(len(t), np.nan), np.full(len(t), np.nan), {}, []
for sp in ('train', 'eval', 'test'):
    st = np.load(D / sp / 'robot_states.npy', mmap_mode='r'); L = np.diff(np.load(D / sp / 'episode_end.npy'), prepend=0)
    for i, e in enumerate(csv.DictReader((D / sp / 'episodes.csv').open())):
        S = np.asarray(st[i, :L[i]], np.float64); n = {}
        for s, (tac, w, k) in SIDE.items():
            x = S[:, w] < .025; c = np.flatnonzero(x[1:] & ~x[:-1]) + 1; n[s] = c; C = S[:, tac] - S[:5, tac].mean(0)
            for j, q in enumerate(c):
                o = np.flatnonzero(~x[q:]); end = q + int(o[0]) if len(o) else len(S)
                if end - q >= 7: closes.append(dict(src=sp, name=e['episode'], side=s, close=q, end=end, label=contact_label(C[min(q + 8, end - 1):min(q + 23, end)].mean(0), PAT[k + '_u']), multi=len(c) > 1))
        rows = (src == sp) & (name == e['episode']); tim[rows] = t[rows] / len(S)
        single[(sp, e['episode'])] = len(n['L']) == 1 and len(n['R']) == 1
        if single[(sp, e['episode'])]:
            a, b = sorted((n['L'][0], n['R'][0])); c = b + int(np.flatnonzero((S[b:, 7] >= .025) | (S[b:, 16] >= .025))[0]) if ((S[b:, 7] >= .025) | (S[b:, 16] >= .025)).any() else len(S) - 1
            path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S[:, np.r_[0:7, 9:16]], axis=0), axis=1))]; ev = [0, a, b, c, len(S) - 1]
            lab[rows] = [next((k + (path[q] - path[ev[k]]) / max(path[ev[k + 1]] - path[ev[k]], 1e-6) for k in range(4) if q <= ev[k + 1]), 4.) if q else 0. for q in t[rows]]
lab = np.minimum(lab, 3)
r = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=['']); r = r[r.n == 1]
closes += [dict(src='real', name=x.run, side=x.side, close=x.close, end=x.close + x.held, label=x.label, multi=False) for x in r.itertuples()]; closes = pd.DataFrame(closes)
joint, torque, touch = low[:, :18], low[:, 18:36], low[:, 36:]
SETS = {'all': [img, joint, torque, np.arcsinh(touch)], 'image+joints': [img, joint], 'joints': [joint], 'touch+torque': [torque, np.arcsinh(touch)], 'all, no touch': [img, joint, torque]}
train = (src == 'train') & ~np.isnan(lab); test1 = np.isin(src, ['eval', 'test']) & ~np.isnan(lab); auc = lambda a, b: np.mean([(b > x).mean() + .5 * (b == x).mean() for x in a]) if len(a) and len(b) else np.nan
def fit(parts, y, seed):
    torch.manual_seed(seed); X = []; sizes = []
    for p in parts:
        mu, sd = p[train].mean(0), p[train].std(0) + 1e-3; X.append(np.clip((p - mu) / sd, -6, 6)); sizes.append(p.shape[1])
    X = torch.tensor(np.concatenate(X, 1), device='cuda', dtype=torch.float32); Y = torch.tensor(y, device='cuda', dtype=torch.float32); idx = torch.tensor(np.flatnonzero(train), device='cuda')
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(.3), torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(1500):
        b = idx[torch.randint(len(idx), (256,), device='cuda')]; x = X[b].clone(); o = 0
        x += .1 * torch.randn_like(x)
        if len(parts) > 1:
            for s in sizes: x[:, o:o + s] *= (torch.rand(len(b), 1, device='cuda') > .15); o += s
        loss = torch.nn.functional.smooth_l1_loss(net(x)[:, 0], Y[b], beta=.1); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(X)[:, 0].cpu().numpy()

E = {'motion': [joint], 'image': [img], 'torque': [torque], 'touch': [np.arcsinh(touch)]}
P = {k: np.stack([fit(v, lab, s) for s in range(3)]) for k, v in E.items()}
S = {'motion only': P['motion'], 'touch only': P['touch'], 'mean of four': sum(P.values()) / 4, 'min of four': np.min(list(P.values()), 0), 'gap motion-touch': P['touch'] - P['motion'], 'gap motion-min(touch,torque)': np.minimum(P['touch'], P['torque']) - P['motion']}
print('held-out error', {k: round(float(np.abs(v - lab)[:, test1].mean()), 2) for k, v in P.items()})
def level(p, c, lo=8, hi=32):
    w = (src == c.src) & (name == c.name) & (t >= c.close + lo) & (t < min(c.close + hi, c.end)); return p[w].mean() if w.any() else np.nan
rows = []
for n, ps in S.items():
    for k, p in enumerate(ps):
        q = closes.assign(v=[level(p, c) for c in closes.itertuples()]).dropna(subset=['v']); row = dict(score=n, seed=k)
        for g, h in (('human', q[q.src.isin(['eval', 'test'])]), ('robot', q[q.src == 'real'])):
            for s in 'LR': e = h[h.side == s]; row[f'{g}_{s}'] = auc(e[e.label == 'empty'].v.to_numpy(), e[e.label == 'grasp'].v.to_numpy())
        if n.startswith('gap'):
            pull = test1 & (lab > 2.1) & (lab < 2.9); row['pull_false_gap>.5'] = (p[pull] < -.5).mean()
            for g, h in (('human', q[q.src.isin(['eval', 'test'])]), ('robot', q[q.src == 'real'])):
                for l in ('empty', 'grasp'): row[f'{g}_{l}>.5'] = (h[h.label == l].v < -.5).mean()
        rows.append(row)
d = pd.DataFrame(rows); d.to_csv(HERE / 'scores_experts.csv', index=False, float_format='%.3f'); pd.set_option('display.width', 220, 'display.max_columns', 20)
print(d.groupby('score', sort=False).mean(numeric_only=True).drop(columns='seed').round(2).T.to_string()); print('sd over seeds, max', d.groupby('score').std(numeric_only=True).drop(columns='seed').max().max().round(2))
