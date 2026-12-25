"""Exploratory steps 2 and 3 of README "Why does the pre-check not reproduce ④'s opening?" (touch through the empty-pattern removal).
2. stage-1 concatenation and P (out_xform models): open predicted (p > 0.5) at any horizon at any frame k = 0..15.
3. concatenation predictor moved towards ④ one step at a time, trained on all 100 demos, 3 seeds, readout as m4_readout.py:
   A0  stage-1 targets (closed at t+h), readout: p(open) > 0.5 at any horizon (for comparison)
   A1  output = the 50-step width chunk of both grippers (states t+1..t+50, normalised as ④'s actions), L1 loss (④'s loss)
   A2  A1 + ④'s augmentations that exist for frozen features: touch baseline offset (p 0.8, 1.5 x the spread of the episode
       baselines, one draw per sample) and proprio dropout 0.3 (joints and torque inputs zeroed)
-> out_xform/step23.txt"""
import os
os.environ['EMPTY_XFORM'] = '1'
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import stage1 as S
torch.set_num_threads(3)
tr = S.demo_split('train'); S.ASD = tr['arm'].std(0) + 1e-6; norm = S.Norm(tr['X']); X, arm, grip = S.tensors(tr, norm)
dims = {m: tr['X'][m].shape[1] for m in S.MODS}; out = []
rb = S.robot_split(); n = len(rb['k']); si = (rb['side'] == 'R').astype(int)
i0 = np.flatnonzero(rb['k'] == 0); blk = np.maximum(np.searchsorted(i0, np.arange(n), 'right') - 1, 0)
Xrec = norm(rb['X']); Xfz = dict(rb['X']); Xfz['image'] = rb['X']['image'][np.where(rb['k'] >= 0, i0[blk], np.arange(n))]; Xfz = norm(Xfz)


def counts(open_, ks=(3, 10)):
    """open_ (n,) bool per frame -> 'miss a / ctrl b / real c' at each k."""
    return {k: '/'.join(str(int((open_ & (rb['k'] == k) & (rb['mode'] == m)).sum())) for m in ('miss', 'ctrl', 'real')) for k in ks}


# ---------------- step 2
import json
lam = json.load(open(S.OUT / 'G_lambda.json'))['lam']; models = S.load_models(dims, lam)
out.append('step 2: stage-1 predictors, open at ANY horizon (0.5-4 s) at ANY frame k = 0..15 (scenes counted; miss / ctrl of 45, real of 25), per seed')
for img, Xr in (('recorded', Xrec), ('frozen', Xfz)):
    for kind in ('concat', 'P'):
        res = []
        for seed in S.SEEDS:
            _, _, lg, _ = S.predict(models, kind, seed, Xr); p = 1 - torch.sigmoid(lg).cpu().numpy()[np.arange(n), si]       # (n, 4)
            d = pd.DataFrame(dict(run=rb['run'], side=rb['side'], mode=rb['mode'], o=(p > .5).any(1) & (rb['k'] >= 0)))
            g = d.groupby(['run', 'side', 'mode']).o.any().reset_index().groupby('mode').o.sum(); res.append('/'.join(str(int(g.get(m, 0))) for m in ('miss', 'ctrl', 'real')))
        out.append(f'  {kind:7s} image {img:8s}: {res}')

# ---------------- step 3
st = tr['S']; Wc = [7, 16]; amean, astd = st[:, Wc].mean(0), st[:, Wc].std(0)
chunk = np.zeros((len(st), 50, 2), np.float32)
for a, b in zip(tr['start'], tr['end']):
    for t in range(a, b):
        idx = np.minimum(np.arange(t + 1, t + 51), b - 1); chunk[t] = (st[idx][:, Wc] - amean) / astd
chunk = torch.as_tensor(chunk, device=S.DEV)
base = np.stack([S.xform(st[a:a + 5].astype(np.float32)).mean(0)[36:216] for a in tr['start']]); off_sd = base.std(0)
off = {'ltouch': torch.as_tensor(np.r_[off_sd[90:], np.zeros(90)] / norm.sd['ltouch'], dtype=torch.float32, device=S.DEV),
       'rtouch': torch.as_tensor(np.r_[off_sd[:90], np.zeros(90)] / norm.sd['rtouch'], dtype=torch.float32, device=S.DEV)}


def train(variant, seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = S.mlp(sum(dims.values()), 512, 100 if variant != 'A0' else 2 * S.ARM_OUT + S.GRIP_OUT).to(S.DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for ep in range(S.EPOCHS):
        for b in torch.randperm(len(arm), generator=g).split(512):
            b = b.to(S.DEV); xb = {m: X[m][b] for m in S.MODS}
            if variant == 'A2':
                keep = (torch.rand(len(b), 1, device=S.DEV) >= .3).float(); xb['joints'], xb['torque'] = xb['joints'] * keep, xb['torque'] * keep
                for m in ('ltouch', 'rtouch'):
                    on = (torch.rand(len(b), 1, device=S.DEV) < .8).float()
                    xb[m] = xb[m] + on * torch.randn(len(b), xb[m].shape[1], device=S.DEV) * 1.5 * off[m]
            y = net(torch.cat([xb[m] for m in S.MODS], 1))
            if variant == 'A0':
                mu, lv, lg = S.split_out(y); loss = S.nll(mu, lv, lg, arm[b], grip[b])
            else:
                loss = F.l1_loss(y.view(-1, 50, 2), chunk[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


out.append('\nstep 3: concatenation predictor moved towards ④ (trained on all 100 demos), single prediction at k = 3 and 10; '
           'open = width > 0.035 m at chunk step 20 / anywhere in the chunk (A0: p(open) > 0.5 at h = 20 / any horizon); miss / ctrl / real per seed')
for variant in ('A0', 'A1', 'A2'):
    for img, Xr in (('recorded', Xrec), ('frozen', Xfz)):
        at20, anyw, first = [], [], []
        for seed in S.SEEDS:
            net = train(variant, seed) if img == 'recorded' else nets[seed]
            if img == 'recorded': nets = globals().setdefault('nets', {}); nets[seed] = net
            with torch.no_grad(): y = net(torch.cat([Xr[m] for m in S.MODS], 1))
            if variant == 'A0':
                _, _, lg = S.split_out(y); p = 1 - torch.sigmoid(lg).cpu().numpy()[np.arange(n), si]; o20, oany = p[:, 2] > .5, (p > .5).any(1)
            else:
                w = y.view(-1, 50, 2).cpu().numpy()[np.arange(n), :, si] * astd[si][:, None] + amean[si][:, None]
                o20, oany = w[:, 20] > .035, (w > .035).any(1)
                mm = oany & (rb['mode'] == 'miss') & (rb['k'] == 3); first.append(int(np.median(np.argmax(w[mm] > .035, 1))) if mm.any() else -1)
            at20.append(counts(o20)); anyw.append(counts(oany))
        out.append(f'  {variant} image {img:8s}: at step 20 {at20} | anywhere {anyw}' + (f' | first open step (k=3 misses) {first}' if first else ''))
    print('\n'.join(out[-2:]), flush=True)
txt = '\n'.join(out); print(txt); (S.OUT / 'step23.txt').write_text(txt + '\n')
