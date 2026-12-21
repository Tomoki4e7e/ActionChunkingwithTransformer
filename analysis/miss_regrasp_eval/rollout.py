"""First-grasp miss -> regrasp of OFF16K, pseudo closed loop and open loop, for a sweep of --gripper-agg-weight / --gripper-agg-fade.

Scene = first close of one gripper in a recorded OFF16K run (Lc = first frame with width < 10 mm). Modes:
  miss   recorded firm first grasp; from Lc on the hand feels an empty close (finger-on-finger pattern of real misses when closed,
         its baseline when open)
  ctrl   the same scenes, the hand feels its recorded grasp (Lc..Lc+15, then held)
  real   recorded real first-grasp misses, tactile Lc..Lc+15 as recorded and then held when closed, baseline when open
Before Lc: chunks of the recorded observations (they fill the ensemble). From Lc, 100 steps (10 s):
  closed loop  joint angles and widths = the commands of the step before (perfect tracking); image frozen at Lc; torque frozen at its
               mean over Lc-10..Lc-1; the tactile of the other hand frozen at Lc-1.
  open loop    recorded images, angles, torques; only the tactile of the hand is replaced (miss), nothing (ctrl, real).
Ensemble and binary gripper: ChunkPolicy._ensemble_step and BinaryGrippers of the controller. Configs: w x fade, 'plain' (option off),
'raw' (first action of the newest chunk).

  python rollout.py <part> <parts>  -> out/part<k>.npz (commands only; chunks are not kept)
"""
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/slip_diagnosis')]
import rt_control_ACT_xela as live                       # noqa: E402
from regrasp_reach_eval import Planner, real_episodes     # noqa: E402
from detect import PATTERN                                # noqa: E402
from replay import CKPT, EMPTY_NORM                       # noqa: E402

W, H = 100, 50
TAC, WIDTH, KEY = {'L': slice(126, 216), 'R': slice(36, 126)}, {'L': 7, 'R': 16}, {'L': 'left', 'R': 'right'}
CONFIGS = [('raw', None, None), ('plain', None, 10)] + [(f'w{w:g}_f{f}', w, f) for w in (.1, .3, 1., 3.) for f in (1, 5, 10, 20, 30)]


class Fixed(torch.nn.Module):
    """Stands in for the image backbone: returns stored features of the frozen images."""
    def forward(self, image):
        return [self.features[self.index]], [self.pos]


def scenes():
    d = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=[''])
    d = d[(d.n == 1) & (d.close >= 30) & (d.close + W < d['T'])]
    out = []
    for r in d.itertuples():
        if r.label == 'grasp' and r.held >= W and pd.isna(r.weight):
            out += [(r.run, r.side, r.close, 'miss'), (r.run, r.side, r.close, 'ctrl')]
        elif r.label == 'empty':
            out.append((r.run, r.side, r.close, 'real'))
    return out


def make_policy(weight, fade):
    p = live.ChunkPolicy.__new__(live.ChunkPolicy)
    p.temporal_agg, p.agg_steps, p.agg_weight, p.num_queries = True, 1, .01, H
    p.gripper_agg_weight, p.gripper_fade, p.gripper_from, p.gripper_closed = weight, fade, {}, {}
    p.chunks, p.time, p.amean, p.astd = deque(), 0, np.zeros(216), np.ones(216)
    p._query = lambda rgb, state, timestep: (p.now, H)
    return p


def pad(chunk):
    out = np.zeros((H, 216))
    out[:, :18] = chunk
    return out


def step(p, chunk, state):
    if p is None:
        return chunk[0].astype(np.float64)
    p.now = pad(chunk)
    return p.step(None, state)[1][:18]


def tactile(S, side, c, mode, k, closed):
    """Tactile of the hand k steps after the close."""
    base = S[:5, TAC[side]].mean(0)
    if mode == 'ctrl':
        return S[c + min(k, 15), TAC[side]]
    if not closed:
        return base
    return S[c + min(k, 15), TAC[side]] if mode == 'real' else base + EMPTY_NORM[side] * PATTERN[f'{KEY[side]}_u']


def main():
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(2)
    todo, configs = scenes()[part::parts], CONFIGS
    planner = Planner(CKPT, 'cuda')
    started = time.time()
    data = []
    with ThreadPoolExecutor(4) as pool:
        for run, side, c, mode in todo:
            e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')))
            ts = range(max(0, c - H + 1), c + W)
            data.append(dict(run=run, side=side, c=c, mode=mode, S=e['S'].astype(np.float64), ts=ts, images=list(pool.map(e['img'], ts))))
    closed, opened = np.zeros((len(todo), len(configs), W, 18), np.float32), np.zeros((len(todo), len(configs), W, 18), np.float32)
    grips = np.zeros((2, len(todo), len(configs), W, 2), np.float32)     # binary command width [closed loop / open loop] [L, R]
    before = []
    for i, d in enumerate(data):
        S, X, c = d['S'], d['S'].copy(), d['c']
        if d['mode'] == 'miss':
            for k in range(W):
                X[c + k, TAC[d['side']]] = tactile(S, d['side'], c, 'miss', k, X[c + k, WIDTH[d['side']]] < .010)
        chunk = np.concatenate([planner([X[t].astype(np.float32) for t in d['ts'][a:a + 64]], d['images'][a:a + 64])[..., :18] for a in range(0, len(d['ts']), 64)])
        n = c - d['ts'].start
        before.append(chunk[:n])
        for j, (name, weight, fade) in enumerate(configs):
            p, g = None if name == 'raw' else make_policy(weight, fade), live.BinaryGrippers()
            for q in range(len(chunk)):
                command = step(p, chunk[q], X[d['ts'].start + q])
                if q >= n:
                    opened[i, j, q - n] = command
                    out, _ = g.apply(command, X[c + q - n])
                    grips[1, i, j, q - n] = out[[7, 16]]
    print('open loop done', round(time.time() - started), 's', flush=True)
    # closed loop: features of the frozen images once, one state per scene x config
    net = planner.model.model
    frozen = torch.stack([torch.from_numpy(np.ascontiguousarray(d['images'][d['c'] - d['ts'].start])).permute(2, 0, 1).float().div(255) for d in data]).cuda()
    states = [d['S'][d['c']].copy() for d in data]
    with torch.inference_mode():
        fixed = Fixed()
        features, position = net.backbones[0](planner.model.image_input(frozen[:, None])[:, 0])
        fixed.features, fixed.pos = features[0], position[0]
    reference = planner([s.astype(np.float32) for s in states], [d['images'][d['c'] - d['ts'].start] for d in data])
    net.backbones[0] = fixed
    index = torch.arange(len(data)).repeat_interleave(len(configs)).cuda()
    dummy = torch.zeros(1, 1, 3, 240, 320, device='cuda')
    mean, std = (torch.as_tensor(planner.stats[k], device='cuda') for k in ('qpos_mean', 'qpos_std'))
    amean, astd = planner.stats['action_mean'][:18], planner.stats['action_std'][:18]

    @torch.inference_mode()
    def infer(X, idx):
        out = []
        for a in range(0, len(X), 512):
            fixed.index = idx[a:a + 512]
            q = (torch.as_tensor(planner.empty_pattern.apply(X[a:a + 512]).astype(np.float32), device='cuda') - mean) / std
            out.append(net(q, dummy.expand(len(q), -1, -1, -1, -1), None)[0][..., :18].cpu().numpy())
        return np.concatenate(out) * astd + amean

    check = np.abs(infer(np.stack(states), torch.arange(len(data)).cuda()) - reference[..., :18])[..., :7].max()
    print('stored features against the full model, max', np.rad2deg(check), 'deg', flush=True)
    rolls = []
    for i, d in enumerate(data):
        S, c = d['S'], d['c']
        x = S[c].copy()
        x[18:36] = S[c - 10:c, 18:36].mean(0)
        other = 'R' if d['side'] == 'L' else 'L'
        x[TAC[other]] = S[c - 1, TAC[other]]
        for name, weight, fade in configs:
            p = None if name == 'raw' else make_policy(weight, fade)
            for q, chunk in enumerate(before[i]):
                step(p, chunk, S[d['ts'].start + q])
            rolls.append((d, p, live.BinaryGrippers(), x.copy()))
    for k in range(W):
        for d, _, _, x in rolls:
            x[TAC[d['side']]] = tactile(d['S'], d['side'], d['c'], d['mode'], k, x[WIDTH[d['side']]] < .010)
        chunk = infer(np.stack([r[3] for r in rolls]), index)
        for r, (d, p, g, x) in enumerate(rolls):
            i, j = divmod(r, len(configs))
            command = step(p, chunk[r], x)
            closed[i, j, k] = command
            out, _ = g.apply(command, x)
            grips[0, i, j, k] = out[[7, 16]]
            x[:18] = out
            x[[8, 17]] = out[[7, 16]] / 2        # mimic joint, as in the recordings
    (HERE / 'out').mkdir(exist_ok=True)
    np.savez_compressed(HERE / 'out' / f'part{part}.npz', scenes=np.array([list(map(str, s)) for s in todo]), configs=np.array([c[0] for c in configs]), closed=closed, opened=opened, grips=grips)
    print('done', round(time.time() - started), 's')


if __name__ == '__main__':
    main()
