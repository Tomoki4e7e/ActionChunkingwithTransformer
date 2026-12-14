"""How far does the policy plan the right-arm regrasp reach, on demo inputs and on real-robot inputs?
(docs/rgb_aug_progress.md §7.12)

Pose axis: from the train demos, the mean right-arm pose (joints 9-15, deg) at the frame the right gripper
starts closing (width < 25 mm), for 5 cm (P5) and 15 cm (P15). proj(pose) = (pose - P5)·(P15 - P5)/|P15 - P5|²:
0 = the 5 cm regrasp pose, 1 = the 15 cm one. Demo values at the actual close: 0 / .29 / .50 / .84 / 1.0.

Plan score of an episode: for t = Lc, Lc+3, ..., Lc+90 (Lc = first frame the LEFT gripper width < 10 mm)
the model gets the episode's own state and image at t and predicts a 50-step chunk; within the chunk take the
step where the predicted right gripper width is smallest (the planned close) and project the right-arm pose
there. Score = median over t.

Inputs:
  demo_<split>  demonstration episodes (state and image of the same episode).
  real          real runs (output/online/<run>/inference.csv observed_* and inputs/*.png), i.e. the states and
                images the robot actually saw. They come from one model's rollouts (default CAM16K, 12-13) but
                are fed to every checkpoint as fixed inputs.
  real+demoLtac the real inputs with ONLY the left-gripper tactile channels (state 126-215, XELA can1)
                replaced by those of a demo test episode of the same sock position. Time alignment on the left
                close: real frame t gets demo frame Lc_demo + (t - Lc_real) (clipped to the episode). Demo episode
                k-th real run of a position uses the (k mod n)-th demo test episode of that position. Images,
                angles, torques and right tactile stay real.

Usage:
  python src/regrasp_reach_eval.py --ckpt A.ckpt B.ckpt --out output/regrasp_reach/<name>
"""
import argparse
import csv
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from attention_eval import load_policy

RIGHT_ARM = list(range(9, 16))
LEFT_TACTILE = slice(126, 216)
POSITIONS = (5.0, 7.5, 10.0, 12.5, 15.0)


def first_below(x, threshold):
    index = np.flatnonzero(x < threshold)
    return int(index[0]) if len(index) else -1


def demo_episodes(dataset_dir, split):
    d = Path(dataset_dir) / split
    states = np.load(d / 'robot_states.npy', mmap_mode='r')
    images = np.load(d / 'camera_right.npy', mmap_mode='r')
    lengths = np.diff(np.load(d / 'episode_end.npy'), prepend=0)
    for i, e in enumerate(csv.DictReader((d / 'episodes.csv').open())):
        yield dict(src='demo_' + split, name=e['episode'], pos=float(re.search(r'([0-9.]+)cm', e['episode']).group(1)),
                   S=np.asarray(states[i, :lengths[i]], dtype=np.float32),
                   img=lambda t, images=images, i=i: np.asarray(images[i, t]))


def real_episodes(pattern, min_steps=200):
    for run in sorted(glob.glob(pattern)):
        run = Path(run)
        S = pd.read_csv(run / 'inference.csv', usecols=[f'observed_{i}' for i in range(216)]).to_numpy(np.float32)
        match = re.search(r'_([0-9.]+)cm', run.name)
        if len(S) >= min_steps and match:
            yield dict(src='real', name=run.name, pos=float(match.group(1)), S=S,
                       img=lambda t, run=run: np.asarray(Image.open(run / 'inputs' / f'{t:06d}.png').convert('RGB')))


def mark_closes(episodes):
    for e in episodes:
        e['Lc'] = first_below(e['S'][:, 7], 0.010)
        e['Rc'] = first_below(e['S'][:, 16], 0.025)


def pose_axis(episodes):
    poses = {p: np.mean([np.rad2deg(e['S'][e['Rc'], RIGHT_ARM]) for e in episodes
                         if e['src'] == 'demo_train' and e['pos'] == p and e['Rc'] >= 0], axis=0) for p in (5.0, 15.0)}
    axis = poses[15.0] - poses[5.0]
    return lambda pose: (pose - poses[5.0]) @ axis / (axis @ axis)


class Planner:
    def __init__(self, ckpt, device):
        self.model, _, _ = load_policy(Path(ckpt), device)
        self.device = device
        with np.load(Path(ckpt).with_name('dataset_stats.npz')) as s:
            self.stats = {k: s[k].astype(np.float32) for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')}

    @torch.inference_mode()
    def __call__(self, states, images):
        q = torch.as_tensor((np.stack(states) - self.stats['qpos_mean']) / self.stats['qpos_std'], device=self.device)
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1).float().div(255)
                         for i in images]).to(self.device)[:, None]
        return self.model(q, x).cpu().numpy() * self.stats['action_std'] + self.stats['action_mean']


def plan_score(planner, proj, states, images):
    actions = planner(states, images)                       # (T, 50, 216)
    step = actions[..., 16].argmin(axis=1)                  # planned right close within each chunk
    poses = np.rad2deg(actions[np.arange(len(actions)), step][:, RIGHT_ARM])
    return float(np.median(proj(poses)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', nargs='+', required=True)
    p.add_argument('--dataset_dir', default='dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    p.add_argument('--splits', nargs='+', default=['test'])
    p.add_argument('--real', default='output/online/eval_camgeom16k_normal_*cm_*',
                   help='Glob of real runs used as fixed inputs')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, default=Path('output/regrasp_reach'))
    args = p.parse_args()

    episodes = [e for s in sorted(set(args.splits) | {'train', 'test'}) for e in demo_episodes(args.dataset_dir, s)]
    episodes += list(real_episodes(args.real))
    mark_closes(episodes)
    proj = pose_axis(episodes)
    used = [e for e in episodes if e['Lc'] >= 0 and (e['src'] == 'real' or e['src'][5:] in args.splits)]
    demo_test = {p: [e for e in episodes if e['src'] == 'demo_test' and e['pos'] == p and e['Lc'] >= 0] for p in POSITIONS}

    rows = []
    for ckpt in args.ckpt:
        planner = Planner(ckpt, args.device)
        tag = '/'.join(Path(ckpt).parts[-3:-1]) + '/' + Path(ckpt).stem
        seen = {}
        for e in used:
            ts = list(range(e['Lc'], min(e['Lc'] + 91, len(e['S'])), 3))
            states = [e['S'][t] for t in ts]
            images = [e['img'](t) for t in ts]
            rows.append(dict(checkpoint=tag, input=e['src'], episode=e['name'], pos=e['pos'],
                             score=plan_score(planner, proj, states, images),
                             executed=float(proj(np.rad2deg(e['S'][e['Rc'], RIGHT_ARM]))) if e['Rc'] >= 0 else np.nan))
            if e['src'] == 'real' and demo_test[e['pos']]:
                k = seen.get(e['pos'], 0)
                seen[e['pos']] = k + 1
                ref = demo_test[e['pos']][k % len(demo_test[e['pos']])]
                swapped = []
                for t, s in zip(ts, states):
                    u = int(np.clip(ref['Lc'] + (t - e['Lc']), 0, len(ref['S']) - 1))
                    s = s.copy()
                    s[LEFT_TACTILE] = ref['S'][u][LEFT_TACTILE]
                    swapped.append(s)
                rows.append(dict(checkpoint=tag, input='real+demoLtac', episode=e['name'], pos=e['pos'],
                                 score=plan_score(planner, proj, swapped, images), executed=np.nan, ref=ref['name']))
        print(tag, flush=True)
        del planner
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / 'per_episode.csv', index=False)
    table = df.pivot_table(index=['checkpoint', 'input'], columns='pos', values='score', aggfunc='mean').round(2)
    gains = df.groupby(['checkpoint', 'input']).apply(
        lambda g: np.polyfit(g.pos, g.score, 1)[0] / 0.1 if g.pos.nunique() > 1 else np.nan, include_groups=False)
    table['gain'] = gains.round(2)   # slope / demo slope (demo: 1.0 over 10 cm)
    table.to_csv(args.out / 'summary.csv')
    pd.set_option('display.width', 250)
    print(table.to_string())


if __name__ == '__main__':
    main()
