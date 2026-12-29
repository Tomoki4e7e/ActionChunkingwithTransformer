#!/usr/bin/env python3
"""rt_control_ACT_xela.py with one more choice: how the arm is commanded while it reaches again after an empty close.

  --rereach-arm current   A (default): every command is that of rt_control_ACT_xela.py
  --rereach-arm latest    B: the newest chunk only
  --rereach-arm jepa      C: the newest chunk plus at most --rereach-rho of older chunks that predicted the present picture

B and C start when a close has too little contact for the gripper width (--rereach-contact), stay on after the reopening,
end when a later close has contact, and start again without the older chunks when that close is empty too. Only the arm of
that hand changes; the grippers and all other options are those of rt_control_ACT_xela.py, which is not modified. The
command changes over between A and B / C in --rereach-blend steps; with --execute, B and C need --rereach-step-cap-deg. All conditions log the same detector to rereach.csv, so
A can be compared from the same moment. ROBOT-UNTESTED. Analysis: analysis/jepa_rereach/README.md"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import rt_control_ACT_xela as base
from rereach import MODES, SIDES, ContactModel, RereachArms

FIELDS = ('step', 'side', 'active', 'event', 'reopened', 'misses', 'shortage', 'level', 'ages', 'errors', 'weights')


class RereachPolicy(base.ChunkPolicy):
    options = None      # parsed arguments; None = rt_control_ACT_xela.py
    rereach = None
    log = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.options
        if o is None:
            return
        scorer = None
        if o.rereach_arm == 'jepa':
            from jepa_reach import JepaScorer
            scorer = JepaScorer(o.rereach_jepa, self.device)
            made_with = scorer.jepa.meta['calib_ckpt']
            if Path(made_with).resolve() != Path(o.ckpt_path).resolve():
                print(f'WARNING: the JEPA errors were calibrated with the plans of {made_with}, not of {o.ckpt_path}', flush=True)
        self.rereach = RereachArms(o.rereach_arm, ContactModel(o.rereach_contact, self.qstd, self.empty_pattern), scorer,
                                   o.rereach_rho, o.rereach_blend, close_below=o.binary_gripper_close_below,
                                   open_above=o.binary_gripper_open_above,
                                   step_cap=None if o.rereach_step_cap_deg is None else np.deg2rad(o.rereach_step_cap_deg))

    def warmup(self):
        times = super().warmup()
        if self.rereach is not None and self.rereach.scorer is not None:    # first forwards of the encoder and predictor
            scorer, state = self.rereach.scorer, np.array(self.qmean)
            for t in range(scorer.jepa.predictor.horizon + 1):
                scorer.observe(t, np.full((240, 320, 3), 128, np.uint8), state)
            plan = np.repeat(state[None, :18], 50, 0)
            for _ in range(2):
                scorer.errors(t, 'right', [(s, plan) for s in range(t)])
            scorer.reset()
        return times

    def reset(self):
        super().reset()
        if self.rereach is not None:
            self.rereach.reset()

    def end_trial(self):
        super().reset()
        if self.rereach is not None:
            self.rereach.end_trial()

    def _ensemble_step(self, rgb, state, timestep):
        t = self.time
        offset, action = super()._ensemble_step(rgb, state, timestep)
        if self.rereach is None:
            return offset, action
        chunks = [(q, np.asarray(c)[:, :18] * self.astd[:18] + self.amean[:18]) for q, c in self.chunks]
        action, log = self.rereach.step(t, state, chunks, action, rgb)
        if not np.isfinite(action).all():
            raise ValueError('Nonfinite re-reach command')
        if self.log is not None:
            for side in SIDES:
                row = log[side]
                self.log.writerow([timestep, side] + [
                    ' '.join(f'{v:.4g}' for v in row[k]) if isinstance(row[k], list) else row[k] for k in FIELDS[2:]])
                if row['event']:
                    print(f'{side} hand at step {timestep}: {row["event"]} (contact shortage {row["shortage"]:.2f})', flush=True)
        return offset, action


def run_steps(rospy, args, policy, obs, commands):
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'inference.csv').exists():
        raise FileExistsError(f'{args.output} already holds a run; choose another --output')
    try:
        with (args.output / 'rereach.csv').open('w', newline='', buffering=1) as file:
            policy.log = csv.writer(file)
            policy.log.writerow(FIELDS)
            RUN_STEPS(rospy, args, policy, obs, commands)
    finally:
        policy.log = None
        policy.end_trial()


RUN_STEPS = base.run_steps


def parse_args(argv=None):
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument('--rereach-arm', choices=MODES, default='current')
    own.add_argument('--rereach-rho', type=float, default=.3)
    own.add_argument('--rereach-blend', type=int, default=10)
    own.add_argument('--rereach-step-cap-deg', type=float,
                     help='B and C: largest change of an arm joint command per step (deg); required with --execute, because the '
                          'newest chunks alone jumped by up to 12 deg per step on the recorded inputs')
    own.add_argument('--rereach-contact', type=Path, default=Path('log/jepa_reach/contact_width.npz'))
    own.add_argument('--rereach-jepa', type=Path, default=Path('log/jepa_reach/jepa.pt'))
    mine, rest = own.parse_known_args(argv)
    rest = [arg for arg in rest if arg != '--xela']
    if '-h' in rest or '--help' in rest:
        print(__doc__, end='\n\n')
        own.print_help()
    args = base.parse_args(rest)
    for key, value in vars(mine).items():
        setattr(args, key, value)
    if args.gripper_agg_weight is None:
        raise SystemExit('--rereach-arm needs the present gripper rule: --temporal-agg --binary-gripper --gripper-agg-weight 1')
    if args.temporal_agg_steps != 1:
        raise SystemExit('--rereach-arm needs --temporal-agg-steps 1 (a new chunk at every step)')
    if args.right_miss_reopen:
        raise SystemExit('--rereach-arm cannot be combined with --right-miss-reopen, which moves the arm itself')
    if not 0 <= args.rereach_rho < .5:
        raise SystemExit('--rereach-rho must be in [0, .5)')
    if args.rereach_blend < 1:
        raise SystemExit('--rereach-blend must be at least 1')
    if args.rereach_step_cap_deg is not None and not 0 < args.rereach_step_cap_deg <= 10:
        raise SystemExit('--rereach-step-cap-deg must be in (0, 10]')
    if args.execute and args.rereach_arm != 'current' and args.rereach_step_cap_deg is None:
        raise SystemExit('--rereach-arm latest / jepa with --execute needs --rereach-step-cap-deg')
    for path in [args.rereach_contact] + [args.rereach_jepa] * (args.rereach_arm == 'jepa'):
        if not path.is_file():
            raise SystemExit(f'{path} is missing (src/fit_contact_width.py, src/train_jepa_reach.py)')
    return args


def main(argv=None):
    args = parse_args(argv)
    RereachPolicy.options = args
    base.ChunkPolicy, base.run_steps = RereachPolicy, run_steps
    print('Arm during a re-reach: ' + json.dumps({k: str(v) for k, v in vars(args).items() if k.startswith('rereach')}), flush=True)
    base.run(args)


if __name__ == '__main__':
    main()
