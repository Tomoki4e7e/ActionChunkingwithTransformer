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

Grasp offset (--grasp_offset scene_shift_fit.npz, docs/rgb_aug_progress.md §7.13): the planned right close pose
(first step of the chunk with the right width < 25 mm) is mapped to the gripper's image position with the joint -> pixel fit of src/scene_shift_fit.py, and compared
with the garment opening in the image at t (from the masks: the dataset's own for demos, --real_masks for real
runs). rdy_plan = opening y - planned gripper y (px; negative = gripper below the opening), median over t.
executed_rdy is the same for the pose at the actual right close. Demo rdy at the close is about -9 to -17 px
(mask based); the real right gripper closed at -19 to -26 px with TAC12K/TACLAST (docs/real_robot_tacaug.md §6).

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
from geometry_target import geometry_target
from residual_tactile import checkpoint_features
from tactile_empty_pattern import checkpoint_pattern

RIGHT_ARM = list(range(9, 16))
LEFT_TACTILE = slice(126, 216)
POSITIONS = (5.0, 7.5, 10.0, 12.5, 15.0)


def first_below(x, threshold):
    index = np.flatnonzero(x < threshold)
    return int(index[0]) if len(index) else -1


def mask_reader(split_dir):
    """episode name -> (t -> opening (x, y) px or None), from the packed sock/foot/gripper masks of a split."""
    d = Path(split_dir)
    if not (d / 'camera_right_sock.packbits.npy').is_file():
        return {}
    packed = {k: np.load(d / f'camera_right_{k}.packbits.npy', mmap_mode='r') for k in ('sock', 'foot', 'gripper')}
    height, width = packed['sock'].shape[2], packed['sock'].shape[3] * 8

    def opening(i, t):
        m = [np.unpackbits(np.asarray(packed[k][i, t]), axis=-1)[:, :width].astype(bool) for k in ('sock', 'foot', 'gripper')]
        target, valid = geometry_target(*m)
        return (target[2] * width / 10, target[3] * height / 10) if valid[2] else None

    names = [e['episode'] for e in csv.DictReader((d / 'episodes.csv').open())]
    return {n: (lambda t, i=i: opening(i, t)) for i, n in enumerate(names)}


def demo_episodes(dataset_dir, split):
    d = Path(dataset_dir) / split
    states = np.load(d / 'robot_states.npy', mmap_mode='r')
    images = np.load(d / 'camera_right.npy', mmap_mode='r')
    lengths = np.diff(np.load(d / 'episode_end.npy'), prepend=0)
    openings = mask_reader(d)
    for i, e in enumerate(csv.DictReader((d / 'episodes.csv').open())):
        yield dict(src='demo_' + split, name=e['episode'], pos=float(re.search(r'([0-9.]+)cm', e['episode']).group(1)),
                   S=np.asarray(states[i, :lengths[i]], dtype=np.float32),
                   img=lambda t, images=images, i=i: np.asarray(images[i, t]), opening=openings.get(e['episode']))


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
        self.model, config, _ = load_policy(Path(ckpt), device, state_transform=True)
        self.device = device
        self.residual = checkpoint_features(ckpt, config)
        # Right empty-close pattern removal (tactile_empty_pattern.py), applied to the measured states in __call__.
        self.empty_pattern = checkpoint_pattern(Path(ckpt).parent, config)
        self.demos = {}
        with np.load(Path(ckpt).with_name('dataset_stats.npz')) as s:
            self.stats = {k: s[k].astype(np.float32) for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')}

    def features(self, episode, dataset_dir):
        """Residual tactile features (T, 2 * dim) of an episode, None for a policy without these tokens."""
        if self.residual is None:
            return None
        if episode['src'] == 'real':
            return self.residual.episode(episode['S'])
        split = episode['src'][5:]
        if split not in self.demos:
            self.demos[split] = self.residual.split(dataset_dir, split)
        return self.demos[split][episode['name']]

    @torch.inference_mode()
    def __call__(self, states, images, features=None):
        states = np.stack(states)
        if self.empty_pattern is not None:
            states = self.empty_pattern.apply(states)
        q = (states - self.stats['qpos_mean']) / self.stats['qpos_std']
        q = torch.as_tensor(q if features is None else np.concatenate([q, np.stack(features)], 1), device=self.device)
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1).float().div(255)
                         for i in images]).to(self.device)[:, None]
        return self.model(q, x).cpu().numpy() * self.stats['action_std'] + self.stats['action_mean']


def planned_close(planner, states, images, features=None):
    """Right-arm pose (rad) at the planned close of each chunk: (narrowest step, first step below 25 mm).

    The narrowest step is used by the score (as before); it lies after the close onset, when the demonstrated
    arm has already moved on (about 15 deg in 20 frames), so the grasp offset uses the onset, like Rc."""
    actions = planner(states, images, features)                       # (T, 50, 216)
    rows = np.arange(len(actions))
    narrowest = actions[..., 16].argmin(axis=1)
    below = actions[..., 16] < 0.025
    onset = np.where(below.any(axis=1), below.argmax(axis=1), narrowest)
    return actions[rows, narrowest][:, RIGHT_ARM], actions[rows, onset][:, RIGHT_ARM]


def plan_score(planner, proj, states, images, features=None):
    return float(np.median(proj(np.rad2deg(planned_close(planner, states, images, features)[0]))))


def grasp_offset(fit, poses, openings):
    """Median over frames of opening y - gripper y (px) for right-arm poses (rad); NaN without masks."""
    if fit is None:
        return np.nan
    gy = poses @ fit['J_right'][1] + fit['b_right'][1]
    dy = [o[1] - g for o, g in zip(openings, gy) if o is not None]
    return float(np.median(dy)) if dy else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', nargs='+', required=True)
    p.add_argument('--dataset_dir', default='dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    p.add_argument('--splits', nargs='+', default=['test'])
    p.add_argument('--real', default='output/online/eval_camgeom16k_normal_*cm_*',
                   help='Glob of real runs used as fixed inputs')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, default=Path('output/regrasp_reach'))
    p.add_argument('--grasp_offset', type=Path,
                   help='scene_shift_fit.npz (src/scene_shift_fit.py): also report rdy_plan, the planned right grasp '
                        'height relative to the garment opening (px)')
    p.add_argument('--real_masks', default='dataset/online_eval/v4_rgb/online',
                   help='prepare_online_eval.py output with the masks of the real runs (for --grasp_offset)')
    args = p.parse_args()
    fit = dict(np.load(args.grasp_offset)) if args.grasp_offset else None

    episodes = [e for s in sorted(set(args.splits) | {'train', 'test'}) for e in demo_episodes(args.dataset_dir, s)]
    episodes += list(real_episodes(args.real))
    if fit is not None:
        real_openings = mask_reader(args.real_masks)
        for e in episodes:
            if e['src'] == 'real':
                e['opening'] = real_openings.get(e['name'])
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
            residual = planner.features(e, args.dataset_dir)
            features = None if residual is None else [residual[t] for t in ts]
            poses, onset_poses = planned_close(planner, states, images, features)
            opening = e.get('opening') if fit is not None else None
            openings = [opening(t) for t in ts] if opening else []
            rows.append(dict(checkpoint=tag, input=e['src'], episode=e['name'], pos=e['pos'],
                             score=float(np.median(proj(np.rad2deg(poses)))),
                             executed=float(proj(np.rad2deg(e['S'][e['Rc'], RIGHT_ARM]))) if e['Rc'] >= 0 else np.nan,
                             rdy_plan=grasp_offset(fit, onset_poses, openings) if openings else np.nan,
                             executed_rdy=grasp_offset(fit, e['S'][e['Rc'], RIGHT_ARM][None], [opening(e['Rc'])])
                             if openings and e['Rc'] >= 0 else np.nan))
            if e['src'] == 'real' and demo_test[e['pos']]:
                k = seen.get(e['pos'], 0)
                seen[e['pos']] = k + 1
                ref = demo_test[e['pos']][k % len(demo_test[e['pos']])]
                swapped, swapped_features = [], None if residual is None else []
                ref_residual = planner.features(ref, args.dataset_dir)
                for t, s in zip(ts, states):
                    u = int(np.clip(ref['Lc'] + (t - e['Lc']), 0, len(ref['S']) - 1))
                    s = s.copy()
                    s[LEFT_TACTILE] = ref['S'][u][LEFT_TACTILE]
                    swapped.append(s)
                    if residual is not None:    # the left token is the demo's too
                        half = residual.shape[1] // 2
                        swapped_features.append(np.concatenate([ref_residual[u, :half], residual[t, half:]]))
                rows.append(dict(checkpoint=tag, input='real+demoLtac', episode=e['name'], pos=e['pos'],
                                 score=plan_score(planner, proj, swapped, images, swapped_features), executed=np.nan, ref=ref['name']))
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
    if fit is not None:
        offsets = df.pivot_table(index=['checkpoint', 'input'], columns='pos', values='rdy_plan', aggfunc='mean').round(1)
        offsets['all'] = df.groupby(['checkpoint', 'input']).rdy_plan.mean().round(1)
        offsets.to_csv(args.out / 'summary_rdy_plan.csv')
        print('\nrdy_plan (px, opening y - planned right gripper y; demo close about -9 to -17)')
        print(offsets.to_string())
        executed = df[df.checkpoint == df.checkpoint.iloc[0]].groupby(['input', 'pos']).executed_rdy.mean().unstack().round(1)
        print('\nexecuted rdy at the actual right close (same fit)')
        print(executed.to_string())


if __name__ == '__main__':
    main()
