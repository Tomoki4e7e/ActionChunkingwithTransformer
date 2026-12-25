"""Why does P give the own touch so little weight after a miss? (exploratory, after stage 1)
For the robot miss / ctrl / real scenes (6-15 steps after the close; stage1.py setting), per expert of the gripper group of the hand:
calibrated P(open at t+20), its precision 1 / mean p(1-p), and its weight. Also how rare opening is in the training targets, and a
joints expert without the two gripper-width channels (retrained, 5 folds, seed 0) to see whether the width makes 'stay closed' certain.
-> out/why_low_touch.txt"""
import json
import numpy as np, pandas as pd, torch
import stage1 as S
S.ASD = (lambda tr: tr['arm'].std(0) + 1e-6)(S.demo_split('train'))
tr = S.demo_split('train'); norm = S.Norm(tr['X']); dims = {m: tr['X'][m].shape[1] for m in S.MODS}
lam = json.load(open(S.OUT / 'G_lambda.json'))['lam']; models = S.load_models(dims, lam)
rb = S.robot_split(); Xr = norm(rb['X']); keep = rb['k'] >= 6; si = (rb['side'] == 'R').astype(int); n = len(si); out = []
rows = []
for seed in S.SEEDS:
    nets, cal = models['P', seed]; ps, ws, prs = [], [], []
    for net in nets:
        mu, lv, lg = S.raw(net, Xr); lgc = lg / cal['temp'][None]; p = torch.sigmoid(lgc)            # (N, M, 2, 4)
        prec = 1 / ((p * (1 - p)).mean(-1) + 1e-3); w = prec / prec.sum(1, keepdim=True)
        ps.append(p.cpu().numpy()); ws.append(w.cpu().numpy()); prs.append(prec.cpu().numpy())
    p, w, pr = np.mean(ps, 0), np.mean(ws, 0), np.mean(prs, 0)
    for i, m in enumerate(S.MODS):
        rows.append(pd.DataFrame(dict(seed=seed, expert=m, mode=rb['mode'], keep=keep, p_open20=1 - p[np.arange(n), i, si, 2],
                                      precision=pr[np.arange(n), i, si], weight=w[np.arange(n), i, si])))
d = pd.concat(rows); d = d[d.keep]
t = d.groupby(['mode', 'expert'], sort=False)[['p_open20', 'precision', 'weight']].median().round(3)
out += ['Gripper group of the hand, robot scenes k = 6..15, median over frames and seeds (calibrated experts of P):', t.to_string()]
# rarity of opening in the training targets
g, nc = tr['grip'], tr['now_closed']
for s, side in enumerate('LR'):
    c = nc[:, s]; opens = (g[:, s, 2] < .5) & c
    out.append(f'train {side}: closed frames {c.mean():.1%}; of them followed by open at t+20: {opens.sum() / c.sum():.2%} ({opens.sum()} frames)')
import diagnose as D
cnt = {'grasp': [0, 0], 'other': [0, 0]}
for a, b in zip(tr['start'], tr['end']):
    for s, side in enumerate('LR'):
        for k, e, l in D.closes(tr['S'][a:b].astype(np.float64), side):
            key = 'grasp' if l == 'grasp' else 'other'; cnt[key][0] += 1; cnt[key][1] += int(e - k <= 20)
out.append(f'train closes: firm {cnt["grasp"][0]} (reopened within 2 s: {cnt["grasp"][1]}), non-grasp {cnt["other"][0]} (reopened within 2 s: {cnt["other"][1]})')
# joints expert without the gripper widths
sub = [c for c in range(36) if c not in (7, 8, 16, 17, 25, 26, 34, 35)]          # value and change of channels 7, 8, 16, 17
Xt = norm(tr['X']); arm = torch.as_tensor(tr['arm'] / S.ASD, device=S.DEV); grip = torch.as_tensor(tr['grip'], device=S.DEV)
fl = S.folds(len(tr['names'])); idx = [np.flatnonzero(np.isin(tr['ep'], f)) for f in fl]
class J(torch.nn.Module):
    def __init__(self, keep_cols):
        super().__init__(); self.c = torch.as_tensor(keep_cols, device=S.DEV); self.m = S.mlp(len(keep_cols), 256, 2 * S.ARM_OUT + S.GRIP_OUT)
    def forward(self, X): return S.split_out(self.m(X['joints'][:, self.c]))
res = {}
for name, cols in (('joints (all 18 channels)', list(range(36))), ('joints without gripper widths', sub)):
    torch.manual_seed(0); oof = np.zeros((len(arm), 2, 4)); po = []
    for f in range(S.NF):
        rest = np.setdiff1d(np.arange(len(arm)), idx[f]); net = J(cols).to(S.DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        g_ = torch.Generator().manual_seed(0)
        for ep in range(S.EPOCHS):
            for b in torch.as_tensor(rest)[torch.randperm(len(rest), generator=g_)].split(512):
                b = b.to(S.DEV); mu, lv, lg = net({'joints': Xt['joints'][b]}); loss = S.nll(mu, lv, lg, arm[b], grip[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            oof[idx[f]] = torch.sigmoid(net({'joints': Xt['joints'][torch.as_tensor(idx[f], device=S.DEV)]})[2]).cpu().numpy()
            po.append(torch.sigmoid(net({'joints': Xr['joints']})[2]).cpu().numpy())
    p = np.mean(po, 0); pr = 1 / ((p * (1 - p)).mean(-1) + 1e-3)
    dd = pd.DataFrame(dict(mode=rb['mode'], p_open20=1 - p[np.arange(n), si, 2], precision=pr[np.arange(n), si]))[keep]
    out.append(f'{name}, uncalibrated, robot scenes: ' + dd.groupby('mode')[['p_open20', 'precision']].median().round(3).to_string().replace('\n', ' | '))
txt = '\n'.join(out); print(txt); (S.OUT / 'why_low_touch.txt').write_text(txt + '\n')
