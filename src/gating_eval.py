"""Does the image gate the grasp?  Counterfactual test of gripper-closing decisions.

sensitivity_eval.py measures how far the arm actions move when the image changes. It does not
look at the grippers, and the decisive event of the task is *when* a gripper closes: the
2026-12-10 real-robot runs of the augmented models closed the left gripper in mid-air although
their attention sat on the gripper and the sock. This tool asks, around every recorded grasp
onset, whether the closing decision follows the image or the proprioceptive state.

For each episode and gripper, the onset T is the first frame whose opening drops below 25 mm
after it was above 40 mm. Frames t in [T - --pre, T + --post] (every --stride) are run as at
inference (z = 0, no temporal aggregation) with these inputs:

  base         image(t),          state(t)
  img_first    image(0),          state(t)   the start pose: gripper far from the garment
  img_back     image(T - --back), state(t)   a nearer view, gripper not yet at the garment
  img_onset    image(T),          state(t)   the view at the moment of grasping
  state_first  image(t),          state(0)

The predicted opening of a gripper is the mean of its first --steps predicted actions (mm);
it counts as closed below 25 mm (the same threshold as attention_eval.phases).

summary.csv, per checkpoint x gripper (left, right, both):
  decisions          frames where base predicts closed while the gripper is still open (> 40 mm)
  veto_first/back    share of those decisions that open again when the image is replaced by
                     img_first / img_back: how often the image can stop a grasp.  0 = never
  trigger            share of frames t <= T - --trigger_gap where base predicts open but
                     img_onset predicts closed: how often the image alone can start a grasp
  state_veto         as veto_first, but for state_first (reference: how much the state decides)
  lead_mean/abs_med  first frame in the window with base closed minus T (negative = early),
                     over onsets where base closes within the window; no_close = share where it
                     never does
  img_arm_deg / state_arm_deg  mean |arm action change| (14 joints, first --steps actions, deg)
                     for img_first / state_first, frames before T
per_frame.csv keeps every frame, per_onset.csv every onset.

  python src/gating_eval.py --ckpt log/.../policy_last.ckpt [more.ckpt ...] \\
      --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split test
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attention_eval import load_policy  # noqa: E402
from residual_tactile import checkpoint_features  # noqa: E402
from tactile_empty_pattern import checkpoint_pattern  # noqa: E402

GRIPPERS = {'left': 7, 'right': 16}      # Opening in metres in the 216-d state.
ARMS = [*range(7), *range(9, 16)]
CLOSED_MM = 25.0
OPEN_MM = 40.0
VARIANTS = ('base', 'img_first', 'img_back', 'img_onset', 'state_first')


def grasp_onset(opening_mm, closed=CLOSED_MM, opened=OPEN_MM):
    """First frame below `closed` after the opening was above `opened`; None if there is none."""
    was_open = np.maximum.accumulate(opening_mm > opened)
    hits = np.flatnonzero((opening_mm < closed) & was_open)
    return int(hits[0]) if len(hits) else None


def summarize(rows, trigger_gap):
    """Summary entries from per-frame rows (dicts with the per_frame.csv fields)."""
    summary = []
    for tag in dict.fromkeys(r['checkpoint'] for r in rows):
        for gripper in (*GRIPPERS, 'both'):
            part = [r for r in rows if r['checkpoint'] == tag and gripper in (r['gripper'], 'both')]
            if not part:
                continue
            closed = lambda r, v: r[f'{v}_mm'] < CLOSED_MM  # noqa: E731
            decisions = [r for r in part if closed(r, 'base') and r['observed_mm'] > OPEN_MM]
            early = [r for r in part if r['rel'] <= -trigger_gap and not closed(r, 'base')]
            before = [r for r in part if r['rel'] < 0]
            rate = lambda xs, f: round(float(np.mean([f(x) for x in xs])), 3) if xs else ''  # noqa: E731
            leads = {}
            for r in sorted(part, key=lambda r: r['rel']):
                key = (r['episode'], r['gripper'])
                leads.setdefault(key, None)
                if leads[key] is None and closed(r, 'base'):
                    leads[key] = r['rel']
            found = [v for v in leads.values() if v is not None]
            summary.append({
                'checkpoint': tag, 'gripper': gripper, 'onsets': len(leads), 'frames': len(part),
                'decisions': len(decisions),
                'veto_first': rate(decisions, lambda r: not closed(r, 'img_first')),
                'veto_back': rate(decisions, lambda r: not closed(r, 'img_back')),
                'trigger': rate(early, lambda r: closed(r, 'img_onset')),
                'state_veto': rate(decisions, lambda r: not closed(r, 'state_first')),
                'lead_mean': round(float(np.mean(found)), 2) if found else '',
                'lead_abs_med': round(float(np.median(np.abs(found))), 2) if found else '',
                'no_close': round(1 - len(found) / len(leads), 3) if leads else '',
                'img_arm_deg': rate(before, lambda r: r['img_first_arm_deg']),
                'state_arm_deg': rate(before, lambda r: r['state_first_arm_deg']),
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', type=Path, nargs='+', required=True)
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--match', help='Regex on episode names (episodes.csv), e.g. "^eval_(d2|none)_normal"')
    parser.add_argument('--pre', type=int, default=40, help='Frames before the onset')
    parser.add_argument('--post', type=int, default=10, help='Frames after the onset')
    parser.add_argument('--back', type=int, default=40, help='img_back is the image at T - back')
    parser.add_argument('--trigger_gap', type=int, default=10, help='trigger counts frames t <= T - gap')
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--steps', type=int, default=5, help='Predicted actions averaged')
    parser.add_argument('--batch', type=int, default=16, help='Frames per forward pass (x 5 variants)')
    parser.add_argument('--cpu-threads', type=int, default=min(4, torch.get_num_threads()),
                        help='PyTorch CPU threads for image preparation and inference '
                             '(default: at most 4, respecting a lower PyTorch setting)')
    parser.add_argument('--out', type=Path, default=Path('output/gating_eval'))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be at least 1')
    torch.set_num_threads(args.cpu_threads)
    print(f'PyTorch CPU threads: {torch.get_num_threads()} (device: {args.device})', flush=True)

    split = args.dataset_dir / args.split
    images = np.load(split / 'camera_right.npy', mmap_mode='r')
    states = np.load(split / 'robot_states.npy', mmap_mode='r')
    lengths = np.diff(np.load(split / 'episode_end.npy'), prepend=0)
    names = [str(i) for i in range(len(lengths))]
    if (split / 'episodes.csv').is_file():
        names = [r['episode'] for r in csv.DictReader((split / 'episodes.csv').open())]
    episodes = [i for i in range(len(lengths)) if not args.match or re.search(args.match, names[i])]

    # Onsets and frames are the same for every checkpoint.
    jobs = []  # (ep, gripper, T, frames)
    skipped = 0
    for ep in episodes:
        length = int(lengths[ep])
        opening = np.asarray(states[ep, :length]) * 1000
        for gripper, dim in GRIPPERS.items():
            onset = grasp_onset(opening[:, dim])
            if onset is None:
                skipped += 1
                continue
            frames = np.arange(max(0, onset - args.pre), min(length, onset + args.post + 1), args.stride)
            jobs.append((ep, gripper, onset, frames))
    print(f'{len(episodes)} episodes, {len(jobs)} onsets ({skipped} gripper tracks without one)', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    def image(ep, t):
        return torch.from_numpy(np.asarray(images[ep, t])).permute(2, 0, 1).float().div(255)

    rows = []
    for ckpt in args.ckpt:
        tag = f'{ckpt.parent.parent.name}/{ckpt.parent.name}/{ckpt.stem}'
        model, config, _ = load_policy(ckpt, args.device, state_transform=True)
        empty_pattern = checkpoint_pattern(ckpt.parent, config)
        with np.load(ckpt.with_name('dataset_stats.npz')) as s:
            stats = {k: s[k].astype(np.float32) for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')}
        steps = min(args.steps, config['policy_config']['num_queries'])
        residual = checkpoint_features(ckpt, config)
        residual = residual and residual.split(args.dataset_dir, args.split)
        for ep, gripper, onset, frames in jobs:
            dim = GRIPPERS[gripper]
            first, back, at = image(ep, 0), image(ep, max(0, onset - args.back)), image(ep, onset)
            state0 = np.asarray(states[ep, 0])
            for b in range(0, len(frames), args.batch):
                ts = frames[b:b + args.batch]
                imgs, qs = [], []
                for t in ts:
                    current, state = image(ep, t), np.asarray(states[ep, t])
                    imgs += [current, first, back, at, current]
                    qs += [state, state, state, state, state0]
                qs = np.stack(qs) if empty_pattern is None else empty_pattern.apply(np.stack(qs))
                qs = (qs - stats['qpos_mean']) / stats['qpos_std']
                if residual:    # like the state: own frame, and frame 0 for state_first
                    h = residual[names[ep]]
                    qs = np.concatenate([qs, np.concatenate([[h[t]] * 4 + [h[0]] for t in ts])], 1)
                qpos = torch.as_tensor(qs, dtype=torch.float32, device=args.device)
                with torch.inference_mode():
                    chunk = model(qpos, torch.stack(imgs).to(args.device)[:, None])[:, :steps].cpu().numpy()
                actions = (chunk * stats['action_std'] + stats['action_mean']).reshape(len(ts), len(VARIANTS), steps, -1)
                opening = actions[..., dim].mean(-1) * 1000          # (frames, variants)
                arms = np.rad2deg(actions[..., ARMS])                # (frames, variants, steps, 14)
                for i, t in enumerate(ts):
                    row = {'checkpoint': tag, 'episode': names[ep], 'gripper': gripper, 'onset': onset,
                           'frame': int(t), 'rel': int(t) - onset,
                           'observed_mm': round(float(states[ep, t, dim]) * 1000, 2)}
                    for v, name in enumerate(VARIANTS):
                        row[f'{name}_mm'] = round(float(opening[i, v]), 2)
                    for name in ('img_first', 'state_first'):
                        v = VARIANTS.index(name)
                        row[f'{name}_arm_deg'] = round(float(np.abs(arms[i, v] - arms[i, 0]).mean()), 4)
                    rows.append(row)
        print(f'{tag}: done', flush=True)
        del model
        torch.cuda.empty_cache()

    if not rows:
        raise SystemExit('no grasp onsets found')
    with (args.out / 'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    onsets = {}
    for r in rows:
        key = (r['checkpoint'], r['episode'], r['gripper'])
        entry = onsets.setdefault(key, {'checkpoint': r['checkpoint'], 'episode': r['episode'],
                                        'gripper': r['gripper'], 'onset': r['onset'], 'predicted_onset': ''})
        if entry['predicted_onset'] == '' and r['base_mm'] < CLOSED_MM:
            entry['predicted_onset'] = r['frame']
    with (args.out / 'per_onset.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['checkpoint', 'episode', 'gripper', 'onset', 'predicted_onset'])
        writer.writeheader()
        writer.writerows(onsets.values())
    summary = summarize(rows, args.trigger_gap)
    with (args.out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Wrote {args.out}/per_frame.csv, per_onset.csv, summary.csv')


if __name__ == '__main__':
    main()
