"""Exploratory (after stage 1, not a criterion): P with its weights from UNcalibrated variances (scale 1, temperature 1), as an ACT
trained on all demos would have them. Criteria 1, 2 and 4 recomputed as in stage1.py. -> out/nocal_check.txt"""
import json, sys
import numpy as np, torch
import stage1 as S
S.ASD = (lambda tr: tr['arm'].std(0) + 1e-6)(S.demo_split('train'))
tr = S.demo_split('train'); norm = S.Norm(tr['X']); dims = {m: tr['X'][m].shape[1] for m in S.MODS}
lam = json.load(open(S.OUT / 'G_lambda.json'))['lam']; models = S.load_models(dims, lam)
for k in list(models):
    if k[0] == 'P':
        nets, cal = models[k]; models[k] = (nets, dict(scale=torch.ones_like(cal['scale']), temp=torch.ones_like(cal['temp'])))
te, ev = S.demo_split('test'), S.demo_split('eval')
ho = {k: np.concatenate([te[k], ev[k]]) for k in ('arm', 'grip', 'S', 'now_closed', 't')}
ho['X'] = {m: np.concatenate([te['X'][m], ev['X'][m]]) for m in S.MODS}; ho['ep'] = np.concatenate([te['ep'], ev['ep'] + len(te['names'])])
ho['start'] = np.r_[te['start'], ev['start'] + len(te['ep'])]; ho['end'] = np.r_[te['end'], ev['end'] + len(te['ep'])]
names = te['names'] + ev['names']; fo = json.load(open(S.ROOT / 'analysis/regrasp_folds/folds.json')); rg = {n for g in 'AB' for _, n in fo[g]}
is_rg = np.array([n in rg for n in names])[ho['ep']]
Xh = norm(ho['X']); st = S.stages(ho); out = []
W = {}
for seed in S.SEEDS:
    mu, v, lg, w = S.predict(models, 'P', seed, Xh); W[seed] = w.cpu().numpy(); m = torch.as_tensor(~is_rg, device=S.DEV)
    out.append(f'seed {seed}: arm {S.arm_rmse_deg(mu[m], ho["arm"][~is_rg]):.3f} deg, transition bal. acc. {S.bal_acc_transition(lg[m], ho["grip"][~is_rg], ho["now_closed"][~is_rg]):.3f}')
rng = np.random.default_rng(0); nulls = [np.stack([S.shifted(st[:, 0], ho, rng), S.shifted(st[:, 1], ho, rng)], 1) for _ in range(500)]
for g in range(4):
    h = g % 2; obs = np.mean([S.eta2(W[s][:, g], st[:, h]) for s in S.SEEDS]); null = [np.mean([S.eta2(W[s][:, g], n[:, h]) for s in S.SEEDS]) for n in nulls]
    out.append(f'{S.GROUPS[g]}: eta2 {obs:.3f}, null95 {np.quantile(null, .95):.3f}')
for a, b in ((0, 1), (0, 2), (1, 2)):
    rs = [np.corrcoef(W[a][:, g, i], W[b][:, g, i])[0, 1] for g in range(4) for i in range(5) if W[a][:, g, i].std() > .02 and W[b][:, g, i].std() > .02]
    out.append(f'seeds {a}-{b}: median r {np.median(rs):.3f} ({len(rs)} pairs)')
Wm = np.mean([W[s] for s in S.SEEDS], 0)
for g in range(4):
    out.append(S.GROUPS[g] + ' mean weights ' + ' '.join(f'{m} {Wm[:, g, i].mean():.2f}' for i, m in enumerate(S.MODS)))
txt = '\n'.join(out); print(txt); (S.OUT / 'nocal_check.txt').write_text(txt + '\n')
