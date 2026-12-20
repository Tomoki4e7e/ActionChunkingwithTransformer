"""Right-arm reach and left regrasp on real inputs, split by what the LEFT gripper actually holds.

Why (2026-12-19): the "real" reach gain of regrasp_reach_eval.py used the 12-13 CAM16K runs. In 15 of those 18 the left
gripper held little or nothing (median contact 8 % of the demos, joint_6 not yet driven, no binary gripper), so a policy
that reacts to the left tactile rightly did not send the right arm on, and scored a low gain. And half of the scored frames
came after the right close, where the "planned close" is the pose already executed. Reach and regrasp must be measured on
different scenes:

  firm   the left close holds the garment (label grasp at +8..+22 and for >= 90 % of the 5-frame windows up to +90, gripper
         stays closed). Question: does the right arm plan a reach that follows the garment position?
           score     median over t of proj(right-arm pose at the planned close), t = Lc, Lc+3, ... < Rc - 5 (before the
                     right close of the recording; at most Lc+90). proj: 0 = demo 5 cm regrasp pose, 1 = 15 cm.
           observed  median proj of the right-arm pose in the input at the same frames: what "keep the pose" would score.
                     The recorded arm already depends on the position (it moved during the left reach), so read the
                     gain against this column, not against 0.
           gain      slope of score over the position / demo slope, with an episode bootstrap 95 % interval.
           L_reopen  share of frames whose plan opens the LEFT gripper beyond 35 mm (should stay near 0).
  weak   the left close holds nothing or little (label none / empty / light). Question: does the policy reopen the left
         gripper instead of going on with the right hand?
           L_reopen  as above, frames Lc+8, +11, ... +38 that lie before Rc - 5 (should be high).
           R_close   share of the same frames whose plan closes the RIGHT gripper below 25 mm within the chunk
                     (the right hand goes on; should be low).

Labels (as output/both_sides/side_eval.py): mean left contact over the window, patterns of
log/tactile_empty_pattern/both.npz (fitted on runs up to 12-14): none = norm < 1500, empty = cos to the empty-close
pattern > 0.85, light = norm < 4000, grasp otherwise. Runs: --real globs with run.json started >= --since (default
2026-12-15, the first day joint_6 was driven) and saved input images. The inputs are rollouts of other policies, fed to
every checkpoint as fixed inputs: this is an open-loop planning check, not a success rate.

  python src/reach_set_eval.py --ckpt A.ckpt B.ckpt --out output/reach_sets/<name>
Writes scenes.csv (the set), per_scene.csv and summary.txt.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

RIGHT_ARM = list(range(9, 16))
LEFT_WIDTH, RIGHT_WIDTH = 7, 16
NONE_BELOW, LIGHT_BELOW, PATTERN_COS = 1500., 4000., .85


def contact_label(contact, pattern):
    """Mean contact (90,) of a window -> none / empty / light / grasp."""
    norm = np.linalg.norm(contact)
    if norm < NONE_BELOW:
        return 'none'
    if contact @ pattern / norm > PATTERN_COS:
        return 'empty'
    return 'light' if norm < LIGHT_BELOW else 'grasp'


def left_scene(states, left_close, pattern, baseline_frames, tactile=slice(126, 216)):
    """'firm', 'weak' or None (too short, reopened, or a grasp that does not last) and the label of the first window."""
    states = np.asarray(states, dtype=np.float64)
    if left_close < 0 or left_close + 30 >= len(states):
        return None, None
    contact = states[:, tactile] - states[:baseline_frames, tactile].mean(0)
    first = contact_label(contact[left_close + 8:left_close + 23].mean(0), pattern)
    if first != 'grasp':
        return 'weak', first
    end = min(left_close + 91, len(states))
    later = [contact_label(contact[t:t + 5].mean(0), pattern) == 'grasp' for t in range(left_close + 23, end - 5, 5)]
    closed = (states[left_close + 8:end, LEFT_WIDTH] < .025).all()
    return ('firm' if closed and np.mean(later) >= .9 else None), first


def frames(scene, left_close, right_close, length):
    """Input frames of a scene, all before the right close of the recording."""
    stop = min(length - 1, right_close - 5 if right_close >= 0 else length)
    ts = range(left_close, left_close + 91, 3) if scene == 'firm' else range(left_close + 8, left_close + 39, 3)
    return [t for t in ts if t < stop]


def bootstrap_gain(pos, score, n=2000, seed=0):
    pos, score = np.asarray(pos), np.asarray(score)
    if len(np.unique(pos)) < 2:
        return np.nan, np.nan, np.nan
    rng, values = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(pos), len(pos))
        if len(np.unique(pos[i])) > 1:
            values.append(np.polyfit(pos[i], score[i], 1)[0] / .1)
    return (np.polyfit(pos, score, 1)[0] / .1, *np.percentile(values, [2.5, 97.5]))


def collect(args):
    from regrasp_reach_eval import demo_episodes, mark_closes, pose_axis, real_episodes
    from tactile_empty_pattern import EmptyPattern
    pattern = EmptyPattern(args.pattern).sides['left'][0]
    demos = [e for split in ('train', 'test') for e in demo_episodes(args.dataset_dir, split)]
    real = []
    for pattern_glob in args.real:
        for run in sorted(glob.glob(pattern_glob)):
            info = Path(run) / 'run.json'
            started = str(json.loads(info.read_text()).get('started', ''))[:10] if info.is_file() else ''
            if started >= args.since and (Path(run) / 'inputs').is_dir():
                for e in real_episodes(run):
                    real.append(dict(e, started=started, binary=bool(json.loads(info.read_text()).get('binary_gripper'))))
    episodes = demos + real
    mark_closes(episodes)
    proj = pose_axis(episodes)
    scenes = []
    for e in episodes:
        if e['src'] == 'demo_train':
            continue
        scene, first = left_scene(e['S'], e['Lc'], pattern, 20 if e['src'] == 'real' else 5)
        ts = frames(scene, e['Lc'], e['Rc'], len(e['S'])) if scene else []
        if len(ts) >= 3:
            scenes.append(dict(e, scene=scene, first=first, ts=ts))
    return scenes, proj


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', nargs='*', default=[], help='Without checkpoints: write scenes.csv and summarize a per_scene.csv already in --out')
    p.add_argument('--dataset_dir', default='dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    p.add_argument('--real', nargs='+', default=['output/online/eval_*cm_*'], help='Globs of real runs')
    p.add_argument('--since', default='2026-12-15', help='Only runs started on or after this day (run.json)')
    p.add_argument('--pattern', default='log/tactile_empty_pattern/both.npz')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    from regrasp_reach_eval import Planner

    scenes, proj = collect(args)
    args.out.mkdir(parents=True, exist_ok=True)
    listing = pd.DataFrame([dict(src=s['src'], name=s['name'], pos=s['pos'], scene=s['scene'], left_label=s['first'], Lc=s['Lc'],
                                 Rc=s['Rc'], frames=len(s['ts']), started=s.get('started', ''), binary=s.get('binary', ''))
                            for s in scenes])
    listing.to_csv(args.out / 'scenes.csv', index=False)
    lines = ['scenes: ' + listing.groupby(['src', 'scene']).size().to_string().replace('\n', ' | '),
             'firm by position: ' + listing[listing.scene == 'firm'].groupby(['src', 'pos']).size().unstack(fill_value=0).to_string().replace('\n', ' | '),
             'weak by label: ' + listing[listing.scene == 'weak'].groupby(['src', 'left_label']).size().to_string().replace('\n', ' | ')]
    print('\n'.join(lines), flush=True)

    rows = []
    for ckpt in args.ckpt:
        planner = Planner(ckpt, args.device)
        tag = '/'.join(Path(ckpt).parts[-3:-1]) + '/' + Path(ckpt).stem
        for s in scenes:
            residual = planner.features(s, args.dataset_dir)
            actions = planner([s['S'][t] for t in s['ts']], [s['img'](t) for t in s['ts']],
                              None if residual is None else [residual[t] for t in s['ts']])       # (T, 50, 216)
            narrowest = actions[..., RIGHT_WIDTH].argmin(1)
            poses = actions[np.arange(len(actions)), narrowest][:, RIGHT_ARM]
            observed = np.stack([s['S'][t][RIGHT_ARM] for t in s['ts']])
            rows.append(dict(checkpoint=tag, src=s['src'], scene=s['scene'], name=s['name'], pos=s['pos'], left_label=s['first'],
                             score=float(np.median(proj(np.rad2deg(poses)))), observed=float(np.median(proj(np.rad2deg(observed)))),
                             L_reopen=float((actions[..., LEFT_WIDTH].max(1) > .035).mean()),
                             R_close=float((actions[..., RIGHT_WIDTH].min(1) < .025).mean())))
        print(tag, flush=True)
        del planner
        torch.cuda.empty_cache()
    if rows:
        pd.DataFrame(rows).to_csv(args.out / 'per_scene.csv', index=False)
    if not (args.out / 'per_scene.csv').is_file():
        (args.out / 'summary.txt').write_text('\n'.join(lines) + '\n')
        return
    d = pd.read_csv(args.out / 'per_scene.csv')     # without --ckpt: summarize the saved plans again
    pd.set_option('display.width', 250)
    short = lambda c: c.split('p03_camgeom')[-1].lstrip('_') or c
    lines.append('\n== firm left grasp: planned right reach (score), the input pose (observed), gain = slope / demo slope [95 % interval]')
    for (src, ckpt), g in d[d.scene == 'firm'].groupby(['src', 'checkpoint'], sort=False):
        by = g.groupby('pos')
        gain, low, high = bootstrap_gain(g.pos, g.score)
        held = np.polyfit(g.pos, g.observed, 1)[0] / .1 if g.pos.nunique() > 1 else np.nan
        lines.append(f"{src:9s} {short(ckpt):75s} n={len(g):3d}  score " + ' '.join(f'{v:5.2f}' for v in by['score'].mean())
                     + '  observed ' + ' '.join(f'{v:5.2f}' for v in by['observed'].mean())
                     + f'  gain {gain:.2f} [{low:.2f}, {high:.2f}] (observed {held:.2f})  L_reopen {g.L_reopen.mean():.0%}')
    lines.append('\n== weak left grasp (nothing or little in the left gripper): reopen the left / go on with the right')
    for (src, ckpt), g in d[d.scene == 'weak'].groupby(['src', 'checkpoint'], sort=False):
        parts = ' '.join(f"{label} n={len(x)} L_reopen {x.L_reopen.mean():.0%} R_close {x.R_close.mean():.0%} |" for label, x in g.groupby('left_label'))
        lines.append(f"{src:9s} {short(ckpt):75s} n={len(g):3d}  L_reopen {g.L_reopen.mean():.0%}  scenes over half {int((g.L_reopen > .5).sum())}  "
                     f"R_close {g.R_close.mean():.0%}   {parts}")
    (args.out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[3:]))


if __name__ == '__main__':
    main()
