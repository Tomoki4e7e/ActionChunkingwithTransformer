#!/usr/bin/env python3
"""rt_control_ACT_xela.py with a switch worked by a person: the newer plans count more while a failure is visible.

  key 1   the failure has begun (closed on nothing, sock slipped off, or the pull stands still)
  key 0   the failure is over (the sock is held again, or the pull goes on; also 5 s after the hand opened if it does not close)

The operation is the same for every failure and for all 18 joints (both arms, both grippers):
  normal     plans averaged as rt_control_ACT_xela.py --temporal-agg-weight 0.01
  after 1    weight exp(-K x age of the plan), K = --switch-weight, reached in --switch-fade steps
  after 0    back to the normal weights in --switch-fade steps, without the plans made before the key 1
--switch-mode record: the keys are only written down and the command stays the normal average (the comparison condition).
In both modes no arm joint command changes by more than --step-cap-deg per step. The gripper rule --gripper-agg-weight must be
off: it would reopen an empty hand before a person can react. rt_control_ACT_xela.py is not modified. Every step is logged in
switch.csv. This program has no emergency stop; Ctrl-C only stops sending. Dry run unless --execute. ROBOT-UNTESTED.
docs/real_robot_handswitch.md"""
import argparse
import csv
import sys

import numpy as np

import rt_control_ACT_xela as base
from rt_control_ACT_collect import Keys

ARMS = np.r_[0:7, 9:16]
MAX_CAP_DEG = 2.0       # recorded average-only runs of ④: up to 1.95 deg per step


class HandSwitch:
    """Weights of the plans of one step. Only numpy; the step numbers are those of ChunkPolicy.time."""

    def __init__(self, k_old, k_new, fade):
        self.k_old, self.k_new, self.fade = float(k_old), float(k_new), int(fade)
        self.on = False
        self.reset()

    def reset(self):
        """After a gap in the inputs all plans are gone and the step number restarts at 0. The switch stays where the person put it."""
        self.since = self.floor = 0     # step of the last key 1; normal average: plans made before `floor` are left out
        self.count = self.fade if self.on else 0

    def press(self, on, t):
        """-> True if this changed the switch"""
        if on == self.on:
            return False
        self.on = on
        if on:
            self.since = t
        else:
            self.floor = self.since
        return True

    def advance(self):
        self.count = min(max(self.count + (1 if self.on else -1), 0), self.fade)
        return self.count / self.fade

    def weights(self, queries, t, level):
        """queries: step at which each plan was made, oldest first."""
        queries = np.asarray(queries)
        normal = np.exp(-self.k_old * np.arange(len(queries))) * (queries >= self.floor)
        age = t - queries
        new = np.exp(-self.k_new * (age - age.min())) if np.isfinite(self.k_new) else (age == age.min()).astype(float)
        return (1 - level) * normal / normal.sum() + level * new / new.sum()


class HandSwitchPolicy(base.ChunkPolicy):
    options = None      # parsed arguments; None = rt_control_ACT_xela.py
    keys = None
    log = None
    switch = None
    sent = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_up()

    def set_up(self):
        o = self.options
        if o is not None:
            self.switch = HandSwitch(self.agg_weight, o.switch_weight, o.switch_fade)
            self.record_only, self.cap, self.sent = o.switch_mode == 'record', np.deg2rad(o.step_cap_deg), None

    def reset(self):
        super().reset()
        if self.switch is not None:     # the last command is kept: the cap also holds over the gap
            self.switch.reset()

    def _ensemble_step(self, rgb, state, timestep):
        t = self.time
        pressed = '' if self.keys is None else ''.join(c for c in self.keys.poll() if c in '01')
        offset, action = super()._ensemble_step(rgb, state, timestep)
        if self.switch is None:
            return offset, action
        average, changed = action[:18].copy(), []
        for key in pressed:
            if self.switch.press(key == '1', t):
                changed.append(key)
                print(f'step {timestep}: failure {"BEGINS" if key == "1" else "is over"}' +
                      (' (written down only)' if self.record_only else ' -> newer plans' if key == '1' else ' -> normal average'), flush=True)
        level, (queries, plans) = self.switch.advance(), zip(*self.chunks)
        weights = self.switch.weights(queries, t, level)
        switched = (weights @ np.stack([plan[t - q][:18] for q, plan in self.chunks])) * self.astd[:18] + self.amean[:18]
        if not np.isfinite(switched).all():
            raise ValueError('Nonfinite switched command')
        if not self.record_only and (level > 0 or self.switch.floor > queries[0]):
            action[:18] = switched
        wanted, capped = action[ARMS].copy(), np.zeros(len(ARMS), bool)
        if self.sent is not None:
            action[ARMS] = np.clip(wanted, self.sent - self.cap, self.sent + self.cap)
            capped = action[ARMS] != wanted
        self.sent = action[ARMS].copy()
        if self.log is not None:
            self.log.writerow([timestep, t, pressed, ''.join(changed), int(self.switch.on), level, self.switch.floor, len(queries),
                               float(weights @ (t - np.array(queries))), int(capped.sum()), *average, *switched, *action[:18]])
        return offset, action


FIELDS = ['step', 'policy_t', 'keys', 'changed', 'on', 'level', 'floor', 'plans', 'mean_age', 'capped_joints'] + [
    f'{name}_{i}' for name in ('average', 'switched', 'command') for i in range(18)]
RUN_STEPS = base.run_steps


def run_steps(rospy, args, policy, obs, commands, keys=None):
    if (args.output / 'inference.csv').exists():
        raise FileExistsError(f'{args.output} already holds a run; choose another --output')
    args.output.mkdir(parents=True, exist_ok=True)
    keys = Keys() if keys is None else keys
    with (args.output / 'switch.csv').open('w', newline='', buffering=1) as file, keys:
        policy.log, policy.keys = csv.writer(file), keys
        policy.log.writerow(FIELDS)
        try:
            RUN_STEPS(rospy, args, policy, obs, commands)
        finally:
            policy.log = policy.keys = None


def parse_args(argv=None):
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument('--switch-mode', choices=('switch', 'record'), required=not {'-h', '--help'} & set(sys.argv if argv is None else argv))
    own.add_argument('--switch-weight', type=float, default=DEFAULT_WEIGHT, help='K; inf = the newest plan only')
    own.add_argument('--switch-fade', type=int, default=5)
    own.add_argument('--step-cap-deg', type=float, default=MAX_CAP_DEG)
    mine, rest = own.parse_known_args(argv)
    if '-h' in rest or '--help' in rest:
        print(__doc__, end='\n\n')
        own.print_help()
    args = base.parse_args([arg for arg in rest if arg != '--xela'])
    for key, value in vars(mine).items():
        setattr(args, key, value)
    if not args.temporal_agg or not args.binary_gripper or args.temporal_agg_steps != 1 or args.temporal_agg_weight != .01:
        raise SystemExit('needs --temporal-agg --binary-gripper, --temporal-agg-weight 0.01 and --temporal-agg-steps 1')
    if args.gripper_agg_weight is not None or args.right_miss_reopen or args.right_j6_offset_deg:
        raise SystemExit('--gripper-agg-weight, --right-miss-reopen and --right-j6-offset-deg must be off in this trial')
    if not mine.switch_weight >= .05:       # also refuses nan
        raise SystemExit('--switch-weight must be at least 0.05')
    if mine.switch_fade < 1 or not 0 < mine.step_cap_deg <= MAX_CAP_DEG:
        raise SystemExit(f'need --switch-fade >= 1 and 0 < --step-cap-deg <= {MAX_CAP_DEG}')
    return args


DEFAULT_WEIGHT = .2     # chosen on recorded runs: analysis/hand_switch/README.md


def main(argv=None):
    args = parse_args(argv)
    if not Keys().usable:
        raise SystemExit('needs an interactive terminal: the keys 1 and 0 would not work')
    HandSwitchPolicy.options = args
    base.ChunkPolicy, base.run_steps = HandSwitchPolicy, run_steps
    print(f'Switch mode: {args.switch_mode}' + (' (keys are written down, the command stays the normal average)' if args.switch_mode == 'record'
          else f', K = {args.switch_weight}') + f', at most {args.step_cap_deg} deg per step. Keys: 1 = failure begins, 0 = failure is over', flush=True)
    base.run(args)


if __name__ == '__main__':
    main()
