"""Frame features for progress.py: pooled image tokens of the OFF16K backbone (mean + max), joints, torque, tactile contact.
Streams frames in batches of 64 -> feat.npz (float16)."""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/slip_diagnosis')]
from regrasp_reach_eval import Planner, demo_episodes
from replay import CKPT
torch.set_num_threads(4); model = Planner(CKPT, 'cuda').model; PAT = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
def tact(S):
    out = []
    for tac, k in ((slice(126, 216), 'left'), (slice(36, 126), 'right')):
        C = S[:, tac] - S[:5, tac].mean(0); u = PAT[f'{k}_u']; out.append(C - np.outer(C @ u, u))
    return np.concatenate(out, 1)
F, X, M = [], [], []
@torch.inference_mode()
def image(frames):
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
    f = model.model.input_proj(model.model.backbones[0](model.image_input(x)[:, 0])[0][0]).flatten(2)
    return torch.cat([f.mean(2), f.amax(2)], 1).half().cpu().numpy()
def add(src, name, S, img, ts):
    T = tact(S.astype(np.float64))
    for a in range(0, len(ts), 64): F.append(image([np.array(img(t)) for t in ts[a:a + 64]]))
    X.append(np.concatenate([S[ts][:, :36], T[ts] / 1000], 1).astype(np.float32)); M.extend((src, name, t) for t in ts)
for sp in ('train', 'eval', 'test'):
    for e in demo_episodes(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb', sp): add(sp, e['name'], e['S'], e['img'], list(range(0, len(e['S']), 4)))
c = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=['']); c = c[c.n == 1]
for run, g in c.groupby('run'):
    f = ROOT / 'output/online' / f'eval_{run}'; S = pd.read_csv(f / 'inference.csv', usecols=[f'observed_{i}' for i in range(216)]).to_numpy(np.float32)
    ts = sorted({t for k in g.close for t in range(k - 20, k + 101, 4) if 0 <= t < len(S)})
    add('real', run, S, lambda t: Image.open(f / 'inputs' / f'{t:06d}.png').convert('RGB'), ts)
m = np.array(M, dtype=object); np.savez(HERE / 'feat.npz', image=np.concatenate(F), low=np.concatenate(X), src=m[:, 0].astype(str), name=m[:, 1].astype(str), t=m[:, 2].astype(int)); print(len(M), 'frames')
