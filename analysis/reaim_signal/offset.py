"""Is "how far is the gripper from a place where a grasp works" readable without new demonstrations?

At each first close (5 frames before the width falls below 25 mm) and at the later re-closes of the r1 / r2 runs: gripper position
relative to the garment opening (px), from the model's own geometry head (trained as an auxiliary loss on the demonstrations; image only)
and, for the gripper, also from the joint -> pixel fit. Demonstrated closes give the reference (mean, covariance per arm).
One pass of the backbone per frame, frames in small batches.  -> offsets.csv, fig_offsets.png
"""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/slip_diagnosis')]
from regrasp_reach_eval import Planner, demo_episodes
from geometry_target import geometry_target
from replay import CKPT
torch.set_num_threads(4)
D = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
fit = np.load(D / 'scene_shift_fit.npz', allow_pickle=True); print('fit keys', fit.files)
W, ARM = {'L': 7, 'R': 16}, {'L': slice(0, 7), 'R': slice(9, 16)}
LEAD = 5
items = []      # meta, image loader, joints
for split in ('train', 'test'):
    packed = {k: np.load(D / split / f'camera_right_{k}.packbits.npy', mmap_mode='r') for k in ('sock', 'foot', 'gripper')}
    for i, e in enumerate(demo_episodes(D, split)):
        for s in 'LR':
            c = np.flatnonzero(e['S'][:, W[s]] < .025)
            if len(c) and c[0] > LEAD:
                t = int(c[0]) - LEAD
                target, valid = geometry_target(*[np.unpackbits(np.asarray(packed[k][i, t]), axis=-1)[:, :320].astype(bool) for k in ('sock', 'foot', 'gripper')])
                items.append((dict(src='demo_' + split, run=e['name'], side=s, n=1, label='demo', t=t, **{f'm{j}': float(target[j]) if valid[j] else np.nan for j in range(8)}), np.array(e['img'](t)), e['S'][t, :18].copy()))
closes = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=[''])
for (run, side), g in closes.groupby(['run', 'side']):
    f = ROOT / 'output/online' / f'eval_{run}'; S = pd.read_csv(f / 'inference.csv', usecols=[f'observed_{i}' for i in range(18)]).to_numpy(np.float32)
    for r in g[g.n <= 12].itertuples():
        t = r.close - LEAD - 2
        items.append((dict(src='real', run=run, side=side, n=r.n, label=r.label, t=t), np.asarray(Image.open(f / 'inputs' / f'{t:06d}.png').convert('RGB')), S[t]))
print(len(items), 'frames')
p = Planner(CKPT, 'cuda').model; p._capture = True; out = []
with torch.inference_mode():
    for a in range(0, len(items), 32):
        x = torch.stack([torch.from_numpy(np.array(i[1])).permute(2, 0, 1).float().div(255) for i in items[a:a + 32]]).cuda()[:, None]
        p._tokens, p._pos, p._memory = [], [], None
        feats, pos = p.model.backbones[0](p.image_input(x)[:, 0]); p._tokens = p._tokens or [p.model.input_proj(feats[0])]; p._pos = p._pos or [pos[0]]
        p._tokens, p._pos = p._tokens[-1:], p._pos[-1:]
        out.append(p.geometry_prediction().cpu().numpy())
G = np.concatenate([np.asarray(o) for o in out]) * np.tile([32., 24.], 4)
rows = []
for (m, _, q), g in zip(items, G):
    arm = 'left' if m['side'] == 'L' else 'right'
    px = fit[f'J_{arm}'] @ q[ARM[m['side']]] + fit[f'b_{arm}']
    rows.append(dict(m, open_x=g[2], open_y=g[3], il_dx=g[4], il_dy=g[5], ir_dx=g[6], ir_dy=g[7], grip_x=px[0], grip_y=px[1]))
d = pd.DataFrame(rows)
for j in range(8): d[f'm{j}'] = d[f'm{j}'] * (32 if j % 2 == 0 else 24)
d.to_csv(HERE / 'offsets.csv', index=False, float_format='%.2f')
q = d[d.src == 'demo_test']; print('geometry head against the masks, demo test, median abs error px', {n: round(float((q[a] - q[b]).abs().median()), 1) for n, a, b in (('open_x', 'open_x', 'm2'), ('open_y', 'open_y', 'm3'), ('il_dx', 'il_dx', 'm4'), ('il_dy', 'il_dy', 'm5'), ('ir_dx', 'ir_dx', 'm6'), ('ir_dy', 'ir_dy', 'm7'))})
