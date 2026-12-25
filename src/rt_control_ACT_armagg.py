#!/usr/bin/env python3
"""rt_control_ACT_xela.py with one more option: --arm-agg-weight K, the weights of the plans in the average of BOTH ARMS.

K = 0 weights all plans the same, K = 0.05 gives a plan of age a the weight exp(-0.05 a): newest first, the same direction as
--gripper-agg-weight (and the opposite of --temporal-agg-weight, where the OLDEST plan has weight 1). The same weights at every
moment of the run; nothing depends on the grippers or on time. Without the option every command is identical to
rt_control_ACT_xela.py. The grippers and their options (--gripper-agg-weight, --gripper-agg-fade) are not changed: after a
reopening the older plans of that arm still fade out as before, on top of these weights. All other options, the loop, the
checks and the log are those of rt_control_ACT_xela.py, which is not modified; run.json gets the key arm_agg_weight.
Analysis and trial plan: analysis/arm_agg_weight/README.md"""
import argparse

import numpy as np

import rt_control_ACT_xela as base

ARMS = np.r_[0:7, 9:16]
MAX_WEIGHT = 0.2        # beyond this the average is close to the newest plan alone, which stalls the arm in simulation


class ArmAggPolicy(base.ChunkPolicy):
    arm_agg_weight = None

    def _reopening_grippers(self, raw, covered, queries, weights, state, t):
        if self.arm_agg_weight is None:
            return super()._reopening_grippers(raw, covered, queries, weights, state, t)
        before = dict(self.gripper_from), dict(self.gripper_closed)
        super()._reopening_grippers(raw, covered, queries, weights, state, t)
        # The same step again with the arm weights, from the same internal state; only the arm joints are taken from it.
        self.gripper_from, self.gripper_closed = before
        newest_first = np.exp(-self.arm_agg_weight * (len(covered) - 1 - np.arange(len(covered))))
        newest_first /= newest_first.sum()
        arms = newest_first @ covered
        super()._reopening_grippers(arms, covered, queries, newest_first, state, t)
        raw[ARMS] = arms[ARMS]


def parse_args(argv=None):
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument('--arm-agg-weight', type=float)
    mine, rest = own.parse_known_args(argv)
    rest = [arg for arg in rest if arg != '--xela']     # accepted and not needed, so the usual command line works
    if '-h' in rest or '--help' in rest:
        print(__doc__, end='\n\n')
    args = base.parse_args(rest)
    args.arm_agg_weight = mine.arm_agg_weight
    if mine.arm_agg_weight is not None:
        if args.gripper_agg_weight is None:
            raise SystemExit('--arm-agg-weight needs --gripper-agg-weight (and --temporal-agg, --binary-gripper)')
        if not 0 <= mine.arm_agg_weight <= MAX_WEIGHT:      # also refuses nan
            raise SystemExit(f'--arm-agg-weight must be in [0, {MAX_WEIGHT}]')
    return args


def main(argv=None):
    args = parse_args(argv)
    ArmAggPolicy.arm_agg_weight = args.arm_agg_weight
    base.ChunkPolicy = ArmAggPolicy
    print(f'Arm average: {"as rt_control_ACT_xela.py" if args.arm_agg_weight is None else f"newest first, weight exp(-{args.arm_agg_weight} x age)"}', flush=True)
    base.run(args)


if __name__ == '__main__':
    main()
