"""Exploratory: does ④'s proprio dropout (angles + torque token zeroed in 30 % of the training samples) explain why ④ opens on
synthetic misses while the stage-1 concatenation predictor does not? Concatenation predictor with joints + torque inputs set to
their mean (0 after z-scoring) in 30 % of the training samples; touch through the empty-pattern removal; 5 folds x 3 seeds,
calibrated as stage 1. Opening counts as open_counts.py (image frozen at the close). -> out_xform/concat_pdrop.txt"""
import os
os.environ['EMPTY_XFORM'] = '1'
import numpy as np, torch
import stage1 as S
tr = S.demo_split('train'); S.ASD = tr['arm'].std(0) + 1e-6; norm = S.Norm(tr['X']); X, arm, grip = S.tensors(tr, norm)
dims = {m: tr['X'][m].shape[1] for m in S.MODS}; fl = S.folds(len(tr['names'])); idx = [np.flatnonzero(np.isin(tr['ep'], f)) for f in fl]
rb = S.robot_split(); i0 = np.flatnonzero(rb['k'] == 0); blk = np.maximum(np.searchsorted(i0, np.arange(len(rb['k'])), 'right') - 1, 0)
rb['X']['image'] = rb['X']['image'][np.where(rb['k'] >= 0, i0[blk], np.arange(len(rb['k'])))]; Xr = norm(rb['X']); si = (rb['side'] == 'R').astype(int)
out = []
for p_drop in (0.0, 0.3):
    res = {'miss': [], 'ctrl': [], 'real': []}
    for seed in S.SEEDS:
        nets = []
        for f in range(S.NF):
            rest = torch.as_tensor(np.setdiff1d(np.arange(len(arm)), idx[f]), device=S.DEV); torch.manual_seed(seed)
            net = S.ConcatNet(dims).to(S.DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); g = torch.Generator().manual_seed(seed)
            for ep in range(S.EPOCHS):
                net.train()
                for b in rest[torch.randperm(len(rest), generator=g).to(S.DEV)].split(512):
                    xb = {m: X[m][b] for m in S.MODS}; keep = (torch.rand(len(b), 1, device=S.DEV) >= p_drop).float()
                    xb['joints'], xb['torque'] = xb['joints'] * keep, xb['torque'] * keep
                    mu, lv, lg = net(xb); loss = S.nll(mu, lv, lg, arm[b], grip[b]); opt.zero_grad(); loss.backward(); opt.step()
            nets.append(net.eval())
        cal = S.oof_cal('concat', nets, X, arm, grip, idx)
        mu, v, lg, w = S.ensemble([S.fused('concat', n, cal, Xr) for n in nets]); p = 1 - torch.sigmoid(lg).cpu().numpy()[np.arange(len(si)), si, 2]
        for m in res: res[m].append(int(((p > .5) & (rb['k'] == 10) & (rb['mode'] == m)).sum()))
    out.append(f'concatenation, proprio dropout {p_drop}: open at k=10 (seeds) miss {res["miss"]} /45, ctrl {res["ctrl"]} /45, real {res["real"]} /25')
    print(out[-1], flush=True)
(S.OUT / 'concat_pdrop.txt').write_text('\n'.join(out) + '\n')
