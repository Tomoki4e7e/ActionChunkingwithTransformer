"""Input tokens for ACT, one per gripper, at every step of the motion (no window after a gripper close, no threshold):
  surprise   how the measured touch differs from what image + joints + the touch of 2 s ago make likely: asinh(z), z = (expected - observed) / sigma of the
             log contact norm (Gaussian network with its own sigma), and expected, observed, log sigma
  progress   7 learned stages (cut from touch + torque without labels), progress mixed by stage-dependent attention over image / joint / torque / touch, and
             the progress of each modality
Background and validation: analysis/learned_stage_progress/README.md. Everything is causal; training demonstrations get out-of-fold values.
  python src/progress_tokens.py extract [feat] [ckpt]   10 Hz features -> <WORK>/<feat>/<src>__<episode>.npz (stops after 100 s, run again to go on);
                                                        ckpt = the frozen policy whose image features are used (default OFF16K)
  python src/progress_tokens.py fit <folder> [feat] [ckpt]    networks and tokens -> <folder>/{nets.pt, tokens_<split>.npz}   (folder for train_progress_tokens.py)
Regrasp demonstrations (eval / test splits) are never used for fitting."""
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'analysis/progress_act'
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
MOD, K, D, BACK, LAG = ('image', 'joint', 'torque', 'touch'), 7, 64, 6, 20      # BACK 0.6 s, LAG 2 s at 10 Hz
GROUPS = {'surprise': [0, 1, 2, 3, 16], 'progress': [*range(4, 16), 17]}       # channels of one gripper's token; the last one = given
DIM = 18


def linear(*sizes):
    return torch.nn.Linear(*sizes)


class ProgressNet(torch.nn.Module):
    """Stage and progress per modality; stage queries attend over the modality tokens and mix them (analysis/learned_stage_progress/train.py)."""
    def __init__(self, sizes):
        super().__init__()
        self.enc = torch.nn.ModuleList(torch.nn.Sequential(linear(n, D), torch.nn.LayerNorm(D), torch.nn.ReLU(), torch.nn.Dropout(.3), linear(D, D), torch.nn.ReLU()) for n in sizes)
        self.gate = torch.nn.Sequential(linear(D * len(sizes), 128), torch.nn.ReLU(), torch.nn.Dropout(.3), linear(128, K))
        self.Q, self.key, self.emb = torch.nn.Parameter(torch.randn(K, D)), linear(D, D), torch.nn.Parameter(torch.randn(len(sizes), D) * .1)
        self.st, self.pr = (torch.nn.ModuleList(linear(D, K) for _ in sizes) for _ in range(2))
        self.register_buffer('low', torch.zeros(5, K))
        self.register_buffer('high', torch.ones(5, K))

    def forward(self, xs, keep):
        h = torch.stack([f(x) for f, x in zip(self.enc, xs)], 1)
        g = self.gate((h * keep[..., None]).flatten(1))
        A = (torch.einsum('kd,bmd->bkm', self.Q, self.key(h + self.emb)) / D ** .5).masked_fill(keep[:, None] == 0, -1e4).softmax(2)
        a = (g.softmax(1)[..., None] * A).sum(1)
        lm, sm = (torch.stack([f(h[:, i]) for i, f in enumerate(fs)], 1) for fs in (self.st, self.pr))
        return g, (a[..., None] * lm).sum(1), (a[..., None] * sm).sum(1), lm, sm

    def read(self, xs):
        """-> stage probabilities (B, K), progress 0..1 (B, 5): mixed, image, joint, torque, touch."""
        _, lo, sc, lm, sm = self(xs, xs[0].new_ones(len(xs[0]), len(xs)))
        z, s = torch.cat([lo[:, None], lm], 1).softmax(2), torch.cat([sc[:, None], sm], 1)
        s = ((s - self.low) / (self.high - self.low).clamp(min=.1)).clamp(0, 1)
        return z[:, 0], (z * (torch.arange(K, device=z.device) + s)).sum(2) / K


def forecaster(n):
    return torch.nn.Sequential(linear(n, 128), torch.nn.ReLU(), torch.nn.Dropout(.3), linear(128, 64), torch.nn.ReLU(), linear(64, 4))


class Encoder(torch.nn.Module):
    """Networks of the 5 folds with their input scaling. Input: features of one episode from its first frame (extract)."""
    def __init__(self, folds=5):
        super().__init__()
        for name, shape in (('im_mean', (1024,)), ('im_basis', (1024, 64)), ('m0', (128,)), ('s0', (128,)), ('m1', (36,)), ('s1', (36,)), ('m2', (36,)), ('s2', (36,)), ('m3', (360,)), ('s3', (360,)), ('mf', (122,)), ('sf', (122,))):
            self.register_buffer(name, torch.zeros(shape))
        self.progress = torch.nn.ModuleList(ProgressNet((128, 36, 36, 360)) for _ in range(folds))
        self.touch = torch.nn.ModuleList(forecaster(122) for _ in range(folds))

    def pair(self, now, back, lag):
        """Features of the same steps: now, 0.6 s ago, 2 s ago -> 4 modality inputs, forecaster input (both unscaled), observed log contact norm."""
        norm = lambda x: torch.log(.1 + x.view(-1, 2, 90).norm(dim=2))
        im, im_back = ((x['image'] - self.im_mean) @ self.im_basis for x in (now, back))
        xs = [torch.cat([a, a - b], 1) for a, b in ((im, im_back), (now['joint'], back['joint']), (now['torque'], back['torque']), (torch.asinh(now['touch']), torch.asinh(back['touch'])))]
        return xs, torch.cat([im, now['joint'], now['joint'] - back['joint'], norm(lag['touch']), lag['torque'], lag['joint'][:, [7, 16]]], 1), norm(now['touch'])

    def raw(self, e):
        dev = self.im_mean.device
        now = {k: torch.as_tensor(np.asarray(e[k], np.float32), device=dev) for k in MOD}
        n = torch.arange(len(now['joint']), device=dev)
        return self.pair(now, *({k: v[(n - d).clamp(min=0)] for k, v in now.items()} for d in (BACK, LAG)))

    def scale(self, xs, f):
        return ([((x - getattr(self, f'm{i}')) / getattr(self, f's{i}')).clamp(-6, 6) for i, x in enumerate(xs)], ((f - self.mf) / self.sf).clamp(-6, 6))

    @torch.inference_mode()
    def forward(self, e, fold=None):
        """-> tokens (T, 2 * DIM): left, right gripper; z (T, 2)."""
        return tuple(x.cpu().numpy() for x in self.tokens(self.raw(e), fold))

    @torch.inference_mode()
    def tokens(self, inputs, fold=None):
        xs, f, obs = inputs
        xs, f = self.scale(xs, f)
        use = range(len(self.touch)) if fold is None else [fold]
        o = torch.stack([self.touch[i](f) for i in use]).mean(0)
        mean, sd = o[:, :2], (o[:, 2:].clamp(-4, 3) / 2).exp()
        stage, progress = (torch.stack(v).mean(0) for v in zip(*[self.progress[i].read(xs) for i in use]))
        z = (mean - obs) / sd
        one = torch.ones_like(obs[:, :1])
        out = [torch.cat([torch.asinh(z[:, h:h + 1]), mean[:, h:h + 1] / 2, obs[:, h:h + 1] / 2, sd[:, h:h + 1].log(), stage, progress, one, one], 1) for h in (0, 1)]
        return torch.cat(out, 1), z


class ProgressTokens:
    """Stands in for ResidualTactileFeatures: feature_dim and split() for EpisodicDataset."""
    feature_dim = DIM

    def __init__(self, folder, device='cpu'):
        self.folder = Path(folder)

    def split(self, dataset_dir, split):
        with np.load(self.folder / f'tokens_{split}.npz') as z:
            return {k: z[k] for k in z.files}


def contact(states):
    """(T, 216) measured states from the first frame -> left, right contact (T, 180) in kcounts, relative to the first 5 frames, empty-close pattern removed."""
    P = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
    out = []
    for tac, side in ((slice(126, 216), 'left'), (slice(36, 126), 'right')):
        c = states[:, tac].astype(np.float64)
        c = c - c[:5].mean(0)
        out.append(c - np.outer(c @ P[f'{side}_u'], P[f'{side}_u']))
    return np.concatenate(out, 1) / 1000


class ImageReader:
    """Frozen OFF16K: pooled image tokens (network input) and the predicted garment geometry (evaluation only, not a policy input)."""
    def __init__(self, ckpt=None):
        sys.path.insert(0, str(ROOT / 'analysis/slip_diagnosis'))
        from regrasp_reach_eval import Planner
        from replay import CKPT
        self.model = Planner(ckpt or CKPT, 'cuda').model

    @torch.inference_mode()
    def __call__(self, frames):
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
        m = self.model
        maps, pos = m.model.backbones[0](m.image_input(x)[:, 0])
        f = m.model.input_proj(maps[0]).flatten(2)
        geom = m.geom_head(f.transpose(1, 2), pos[0].flatten(2).transpose(1, 2)) if hasattr(m, 'geom_head') else f.new_full((len(f), 8), float('nan'))
        return torch.cat([f.mean(2), f.amax(2)], 1).half().cpu().numpy(), geom.float().cpu().numpy()


def features(states, image, geom):
    return dict(image=image, geom=geom, joint=states[:, :18].astype(np.float32), torque=(states[:, 18:36] - states[:5, 18:36].mean(0)).astype(np.float32), touch=contact(states).astype(np.float16))


def extract(feat='feat', ckpt=None):
    from concurrent.futures import ThreadPoolExecutor
    from regrasp_reach_eval import demo_episodes, real_episodes
    from residual_tactile import load_demos
    out, start, n = WORK / feat, time.time(), 0
    out.mkdir(parents=True, exist_ok=True)
    reader = ImageReader(ckpt)

    def episodes():
        for split in ('train', 'test', 'eval'):
            states = None
            for e in demo_episodes(DATA, split):
                if (out / f"demo_{split}__{e['name']}.npz").is_file():
                    continue
                states = states or {k.split('/', 1)[1]: v for k, v in load_demos(DATA, split)}       # past-only smoothing, as on the robot
                yield dict(e, S=states[e['name']])
        yield from real_episodes(str(ROOT / 'output/online/eval_off16k*'))
    with ThreadPoolExecutor(4) as pool:
        for e in episodes():
            path = out / f"{e['src']}__{e['name']}.npz"
            if path.is_file():
                continue
            parts = [reader(list(pool.map(lambda t: np.array(e['img'](t)), range(a, min(a + 64, len(e['S'])))))) for a in range(0, len(e['S']), 64)]
            np.savez(path, **features(e['S'], *(np.concatenate(p) for p in zip(*parts))))
            n += 1
            if time.time() - start > 100:
                print('stopped at the time limit; run again')
                break
        else:
            print('complete')
    print(n, 'episodes', round(time.time() - start), 's, peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')


def segment(E, train):
    """Unsupervised stages from touch + torque (analysis/learned_stage_progress/segment_free.py, `contact7`)."""
    sys.path.insert(0, str(ROOT / 'analysis/learned_stage_progress'))
    from segment_free import Model, cut
    parts = []
    for x in ([e['torque'] for e in E], [np.log(.1 + np.linalg.norm(e['touch'].astype(np.float32).reshape(-1, 2, 90), axis=2)) for e in E]):
        A = np.concatenate([x[i] for i in train])
        mu, sd = A.mean(0), A.std(0) + 1e-3
        V = np.linalg.svd(((A - mu) / sd)[::8], full_matrices=False)[2][:6]
        w = np.sqrt((((A - mu) / sd @ V.T) ** 2).mean(0).sum())
        parts.append([((y - mu) / sd) @ V.T / w for y in x])
    X = [np.concatenate(p, 1) for p in zip(*parts)]
    model = Model(K, 'level').fit([X[i][::2] for i in train], 0)
    return [np.searchsorted(cut(model.ll(X[i])), np.arange(len(X[i])), side='right') if i in set(train) else None for i in range(len(E))]


def closes_once(e):
    return all(((w[1:] < .025) & (w[:-1] >= .025)).sum() <= 1 for w in (e['joint'][:, 7], e['joint'][:, 16]))


def fit(folder, feat='feat', ckpt=None):
    start = time.time()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    paths = sorted((WORK / feat).glob('demo_*.npz'))
    E = [dict(np.load(p)) for p in paths]
    train = [i for i, (p, e) in enumerate(zip(paths, E)) if p.name.startswith('demo_train') and closes_once(e)]
    lab = segment(E, train)
    enc = Encoder().cuda()
    fold = {i: j % 5 for j, i in enumerate(np.random.default_rng(0).permutation(train))}
    A = torch.tensor(np.concatenate([E[i]['image'] for i in train]).astype(np.float32), device='cuda')
    enc.im_mean.copy_(A.mean(0))
    enc.im_basis.copy_(torch.linalg.svd(A[::8] - A.mean(0), full_matrices=False)[2][:64].T)
    raw = [enc.raw(E[i]) for i in train]
    cat = [torch.cat([r[0][m] for r in raw]) for m in range(4)]
    fc, obs = torch.cat([r[1] for r in raw]), torch.cat([r[2] for r in raw])
    for name, x in zip(('0', '1', '2', '3', 'f'), (*cat, fc)):
        getattr(enc, 'm' + name).copy_(x.mean(0))
        getattr(enc, 's' + name).copy_(x.std(0) + 1e-3)
    cat, fc = enc.scale(cat, fc)
    n = np.array([len(E[i]['joint']) for i in train])
    ep, first, y = np.repeat(np.arange(len(train)), n), np.r_[0, np.cumsum(n)], np.concatenate([lab[i] for i in train])
    Y, f_of = torch.tensor(y, device='cuda'), np.array([fold[i] for i in train])
    for k in range(5):
        rng = np.random.default_rng(k)
        inside = np.flatnonzero(f_of != k)
        rows = np.flatnonzero(np.isin(ep, inside))
        G = [g for j in inside for q in range(K) if len(g := first[j] + np.flatnonzero(y[first[j]:first[j + 1]] == q)) > 4]
        size, begin, stage = (np.array(v) for v in ([len(g) for g in G], [g[0] for g in G], [y[g[0]] for g in G]))
        net = enc.progress[k]
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        for _ in range(1000):
            g = rng.integers(len(G), size=256)
            a, b = np.sort(rng.integers(size[g], size=(2, 256)), 0)
            w = torch.tensor(b > a, device='cuda').float()
            i = torch.tensor(np.r_[begin[g] + a, begin[g] + b, rng.choice(rows, 256)], device='cuda')
            keep = (torch.rand(512, 4, device='cuda') > .3).float()
            keep[keep.sum(1) == 0] = 1
            gate, lo, sc, lm, sm = net([x[i] + .1 * torch.randn_like(x[i]) for x in cat], torch.cat([keep[:256], keep]))
            j = torch.tensor(stage[g], device='cuda')
            d = (sc[256:512] - sc[:256]).gather(1, j[:, None])[:, 0]
            dm = (sm[256:512] - sm[:256]).gather(2, j[:, None, None].expand(-1, 4, 1))[..., 0]
            loss = (F.cross_entropy(gate, Y[i]) + F.cross_entropy(lo, Y[i]) + F.cross_entropy(lm.flatten(0, 1), Y[i].repeat_interleave(4)) - (F.logsigmoid(d) * w).sum() / w.sum()
                    - (F.logsigmoid(dm) * w[:, None]).sum() / w.sum() / 4 + 1e-3 * (sm ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            s = net(cat, torch.ones(len(y), 4, device='cuda'))
            s = torch.cat([s[2][:, None], s[4]], 1)
            for q in range(K):
                g = [v for v, t in zip(G, stage) if t == q]
                net.low[:, q], net.high[:, q] = (s[torch.tensor(np.array([v[e_] for v in g]), device='cuda'), :, q].median(0)[0] for e_ in (0, -1))
        net = enc.touch[k]
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        for _ in range(1500):
            i = torch.tensor(rng.choice(rows, 512), device='cuda')
            o = net(fc[i] + .1 * torch.randn_like(fc[i]))
            loss = F.gaussian_nll_loss(o[:, :2], obs[i], o[:, 2:].clamp(-4, 3).exp())
            opt.zero_grad(); loss.backward(); opt.step()
        print('fold', k, round(time.time() - start), 's', flush=True)
    enc.eval()
    torch.save(dict(state=enc.state_dict(), folds={paths[i].stem: f for i, f in fold.items()}, feat=feat, ckpt=str(ckpt or 'OFF16K')), folder / 'nets.pt')
    for split in ('train', 'test', 'eval'):
        np.savez(folder / f'tokens_{split}.npz', **{p.stem.split('__')[1]: enc(e, fold.get(i))[0] for i, (p, e) in enumerate(zip(paths, E)) if p.name.startswith(f'demo_{split}__')})
    print('stages per train demo in order', len(train), 'demos,', round(time.time() - start), 's, peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')


def load_encoder(folder, device='cuda'):
    enc = Encoder().to(device)
    data = torch.load(Path(folder) / 'nets.pt', map_location=device, weights_only=False)
    enc.load_state_dict(data['state'])
    return enc.eval()


if __name__ == '__main__':
    torch.set_num_threads(4)
    dict(extract=extract, fit=fit)[sys.argv[1]](*sys.argv[2:])
