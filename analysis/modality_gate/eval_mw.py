"""⑫b: arm modality weights on the 40 held-out demos (every 3rd frame) by stage vs the circular-shift null (criterion 4 of the ⑫b
section of README.md) and a swap test. -> analysis/modality_gate/out/m12b_weights.txt, m12b_weights.csv
  python eval_mw.py <ckpt>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'src')]
import eval_act  # noqa: F401  (installs the loader)
import stage1 as S
from eval_act import G
torch.set_num_threads(3)
ck = Path(sys.argv[1]).resolve(); p = G.E.Policy(ck); net = p.model.model
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; STEP = 3 if len(sys.argv) < 3 else int(sys.argv[2])
rows, imgs_all = [], {}
ho = {'S': [], 'ep': [], 't': [], 'start': [], 'end': []}; n0 = 0; names = []
for sp in ('test', 'eval'):
    st = np.load(DATA / sp / 'robot_states.npy', mmap_mode='r'); im = np.load(DATA / sp / 'camera_right.npy', mmap_mode='r')
    L = np.diff(np.load(DATA / sp / 'episode_end.npy'), prepend=0); import csv; nm = [e['episode'] for e in csv.DictReader((DATA / sp / 'episodes.csv').open())]
    for i in range(len(L)):
        if S.PILOT and i >= 2: break
        Sx = np.asarray(st[i, :L[i]], np.float32); ho['start'].append(n0); ho['end'].append(n0 + L[i]); n0 += L[i]
        ho['S'].append(Sx); ho['ep'].append(np.full(L[i], len(names))); ho['t'].append(np.arange(L[i])); names.append(nm[i]); imgs_all[len(names) - 1] = (im, i)
ho = {k: (np.concatenate(v) if k in ('S', 'ep', 't') else np.array(v)) for k, v in ho.items()}
stg = S.stages(ho); sel = np.flatnonzero(ho['t'] % STEP == 0)


def run(states, images):
    out_w, out_mu = [], []
    for a in range(0, len(states), 64):
        x = torch.from_numpy(np.stack(images[a:a + 64])).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
        with torch.inference_mode():
            net(p.qpos(states[a:a + 64], None), p.model.image_input(x), None)
        w = net._mw['w']; wq = torch.cat([w[:, :, None, :1].expand(-1, -1, 1, 7), w[:, :, None, 1:].expand(-1, -1, 1, 7)], -1)
        out_w.append(w.cpu().numpy()); out_mu.append((wq * net._mw['mu']).sum(1).cpu().numpy())        # fused arm plan (B, 50, 14), normalized
    return np.concatenate(out_w), np.concatenate(out_mu)


img = lambda j: np.asarray(imgs_all[ho['ep'][j]][0][imgs_all[ho['ep'][j]][1], ho['t'][j]])
W, MU = run(ho['S'][sel], [img(j) for j in sel])               # W (n, 5, 2)
st = stg[sel]; out = [f'⑫b {ck}', f'{len(sel)} held-out frames (every {STEP}rd)']
d = pd.DataFrame({'ep': ho['ep'][sel], 't': ho['t'][sel], **{f'w_{b}_{arm}': W[:, i, h] for i, b in enumerate(S.MODS) for h, arm in enumerate('LR')}, 'stage_L': st[:, 0], 'stage_R': st[:, 1]})
d.to_csv(HERE / 'out/m12b_weights.csv', index=False, float_format='%.4f')
# circular-shift null on the subsampled frames
sub = dict(start=np.flatnonzero(np.r_[True, d.ep.values[1:] != d.ep.values[:-1]])); sub['end'] = np.r_[sub['start'][1:], len(d)]
rng = np.random.default_rng(0)
for h, arm in enumerate('LR'):
    obs = S.eta2(W[:, :, h], st[:, h]); null = np.array([S.eta2(W[:, :, h], S.shifted(st[:, h], sub, rng)) for _ in range(500)])
    out.append(f'{arm} arm: eta2 {obs:.4f}, null 95 % {np.quantile(null, .95):.4f}, p {(null >= obs).mean():.3f} -> {"PASS" if obs > np.quantile(null, .95) else "FAIL"}')
    out.append('  mean weight by stage of the own hand (open / transition / firm / other):\n' + pd.DataFrame({b: [W[st[:, h] == c, i, h].mean() if (st[:, h] == c).any() else np.nan for c in range(4)] for i, b in enumerate(S.MODS)}, index=['open', 'transition', 'firm', 'other']).round(3).to_string())
# swap test: replace one modality of a frame by the one of a frame of another episode
r = np.random.default_rng(1); ix = r.choice(len(sel), min(600, len(sel)), replace=False); j0 = sel[ix]
donor = np.array([r.choice(sel[ho['ep'][sel] != ho['ep'][j]]) for j in j0])
base_states = ho['S'][j0].copy(); base_imgs = [img(j) for j in j0]; _, mu0 = run(base_states, base_imgs)
CH = {'joints': slice(0, 18), 'torque': slice(18, 36), 'ltouch': slice(126, 216), 'rtouch': slice(36, 126)}; eff = np.zeros((len(j0), 5, 2))
for i, b in enumerate(S.MODS):
    s2, i2 = base_states.copy(), list(base_imgs)
    if b == 'image': i2 = [img(j) for j in donor]
    else: s2[:, CH[b]] = ho['S'][donor][:, CH[b]]
    _, mu1 = run(s2, i2); dd = mu1 - mu0; eff[:, i, 0] = np.sqrt((dd[..., :7] ** 2).mean((1, 2))); eff[:, i, 1] = np.sqrt((dd[..., 7:] ** 2).mean((1, 2)))
from scipy.stats import spearmanr
Wsw = W[ix]; rho = spearmanr(Wsw.mean(0).ravel(), eff.mean(0).ravel())[0]
within = [(b, 'LR'[h], spearmanr(Wsw[:, i, h], eff[:, i, h])[0]) for i, b in enumerate(S.MODS) for h in range(2) if Wsw[:, i, h].std() > .05]
out.append(f'swap test: Spearman over the 10 arm x modality pairs of mean weight vs mean effect {rho:.2f}; within pairs (weight sd > 0.05): ' + ', '.join(f'{b}/{a} {x:.2f}' for b, a, x in within))
out.append('mean weight / effect:\n' + pd.DataFrame({'weight_L': Wsw.mean(0)[:, 0], 'effect_L': eff.mean(0)[:, 0], 'weight_R': Wsw.mean(0)[:, 1], 'effect_R': eff.mean(0)[:, 1]}, index=S.MODS).round(3).to_string())
txt = '\n'.join(out); print(txt); (HERE / 'out/m12b_weights.txt').write_text(txt + '\n')
