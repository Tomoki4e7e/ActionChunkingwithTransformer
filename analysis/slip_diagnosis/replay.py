"""Replay OFF16K step by step on the recorded observations of slips and controls, plus tactile counterfactuals.

Variants of an episode (images, joint angles, torques and the other hand always as recorded):
  actual   recorded observations.
  held     (slips) from the onset on, the tactile of the slipped hand is replaced by its own frames before the slip
           (t-20..t-6 played back and forth): what the policy would plan if that hand still felt the cloth.
  heldtq   as held, and also the external torque of that arm.
  lostL/R  (controls) from the middle of the hold on, the tactile of that hand is what a gripper closed on nothing reads:
           its baseline + the finger-on-finger pattern at its usual strength (synthetic slip).
  earlyL/R (controls) the same from 8 steps after the first close of that hand: positive control, the known reaction
           to an empty close (reopening).
Saved per episode and variant in cache/<run>__<variant>.npz: chunk (T, 50, 18) rad / m, sensor (T, 50, 198) normalized,
seen (T, 216) normalized observed state as the policy sees it.

  python analysis/slip_diagnosis/replay.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(HERE)]
from regrasp_reach_eval import Planner, real_episodes, demo_episodes      # noqa: E402
from detect import SIDES, PATTERN, closed_since                            # noqa: E402

CKPT = ROOT / 'log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift_empty_both_offset/20261218_2350_54/policy_epoch_16000_seed_0.ckpt'
CACHE = HERE / 'cache'
TORQUE = {'L': slice(18, 27), 'R': slice(27, 36)}
EMPTY_NORM = {'L': 4200., 'R': 8000.}      # src/tactile_empty_pattern.py


def hold(S, onset, channels):
    out = S.copy()
    a, b = onset - 20, onset - 5
    loop = np.r_[np.arange(b - 1, a, -1), np.arange(a, b - 1)]
    out[onset:, channels] = S[loop[np.arange(len(S) - onset) % len(loop)]][:, channels]
    return out


def lose(S, onset, side):
    tac, _, key = SIDES[side]
    out = S.copy()
    out[onset:, tac] = S[:5, tac].mean(0) + EMPTY_NORM[side] * PATTERN[f'{key}_u']
    return out


def variants(run, S, event, control):
    yield 'actual', S
    if event is not None:
        tac = SIDES[event.side][0]
        held = hold(S, int(event.onset), tac)
        yield 'held', held
        yield 'heldtq', hold(held, int(event.onset), TORQUE[event.side])
    if control is not None:
        middle = (int(control.start) + int(control.end)) // 2
        for side, (_, width, _) in SIDES.items():
            yield f'lost{side}', lose(S, middle, side)
            close = int(np.flatnonzero(S[:, width] < .010)[0])
            yield f'early{side}', lose(S, close + 8, side)


def main():
    torch.set_num_threads(4)
    CACHE.mkdir(exist_ok=True)
    planner = Planner(CKPT, 'cuda')
    mean, std = planner.stats['action_mean'], planner.stats['action_std']
    events, controls = pd.read_csv(HERE / 'events.csv'), pd.read_csv(HERE / 'controls.csv')
    events, controls = events[events.src == 'real'].set_index('run'), controls[controls.src == 'real'].set_index('run')
    names = list(events.index) + list(controls.index)
    episodes = [e for r in names for e in real_episodes(str(ROOT / 'output/online' / r))]
    episodes += list(demo_episodes(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb', 'test'))
    for e in episodes:
        S, run = e['S'], e['name']
        real = e['src'] == 'real'
        todo = [(v, X) for v, X in variants(run, S, events.loc[run] if real and run in events.index else None,
                                            controls.loc[run] if real and run in controls.index else None)
                if not (CACHE / f'{run}__{v}.npz').is_file()]
        if not todo:
            continue
        images = [e['img'](t) for t in range(len(S))]
        for name, X in todo:
            out = np.concatenate([planner(list(X[a:a + 64]), images[a:a + 64]) for a in range(0, len(X), 64)])
            seen = (planner.empty_pattern.apply(X) - mean) / std
            np.savez(CACHE / f'{run}__{name}.npz', chunk=out[..., :18].astype(np.float32), seen=seen.astype(np.float32),
                     **(dict(sensor=((out[..., 18:] - mean[18:]) / std[18:]).astype(np.float16)) if name == 'actual' else {}))
        print(run, [n for n, _ in todo], flush=True)


if __name__ == '__main__':
    main()
