"""--gripper-agg-weight of rt_control_ACT_xela.py: a closed gripper reopens on the newest plans; closing is unchanged."""
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_xela as live  # noqa: E402

H, CLOSE = 50, 40
L, R = live.LEFT_WIDTH, live.RIGHT_WIDTH


def run(chunk_at, steps, gripper_weight):
    """Ensembled actions (steps, 216) and binary gripper commands (steps, 18); the fingers follow the commands."""
    policy = live.ChunkPolicy.__new__(live.ChunkPolicy)
    policy.temporal_agg, policy.agg_steps, policy.agg_weight, policy.num_queries = True, 1, .01, H
    policy.gripper_agg_weight, policy.gripper_from, policy.gripper_closed = gripper_weight, {}, {}
    policy.chunks, policy.time = deque(), 0
    policy.amean, policy.astd = np.zeros(216), np.ones(216)
    state = np.zeros(216)
    state[[L, R]] = .05
    policy._query = lambda rgb, state_, timestep: (chunk_at(policy.time, state_), H)
    grippers, actions, commands = live.BinaryGrippers(), [], []
    for _ in range(steps):
        actions.append(policy.step(None, state)[1])
        command, _ = grippers.apply(actions[-1][:18], state)
        commands.append(command)
        state = state.copy()
        state[[L, R]] = command[[L, R]]
    return np.stack(actions), np.stack(commands)


def plans(miss):
    """Both grippers are planned to close at step CLOSE (every chunk agrees, as on the robot the plan is ahead of the
    state). `miss`: once the left is closed, each new chunk opens it for its first 20 steps (robot: re-close planned 8-20 steps ahead) and closes it again."""
    def chunk_at(t, state):
        chunk = np.zeros((H, 216))
        chunk[:, 0] = t + np.arange(H)                       # an arm joint
        steps = t + np.arange(H)
        chunk[:, [L, L + 1, R, R + 1]] = np.where(steps < CLOSE, .05, 0.)[:, None]
        if miss and state[L] < .005:
            chunk[:20, [L, L + 1]] = .05
        if miss and state[L] > .045 and t > CLOSE:          # open again after the miss: bring the left arm back,
            chunk[:, 1] = -1.                               # close about 2 s later
            chunk[:20, [L, L + 1]] = .05
        return chunk
    return chunk_at


class GripperAggTest(unittest.TestCase):
    def test_without_the_option_the_reopening_is_averaged_away(self):
        _, commands = run(plans(miss=True), 150, None)
        self.assertEqual(int(np.flatnonzero(commands[:, L] < .025)[0]), CLOSE + 1)
        self.assertTrue((commands[CLOSE + 5:, L] == 0).all())

    def test_close_is_unchanged_and_a_held_grasp_stays_closed(self):
        usual, with_option = run(plans(miss=False), 150, None), run(plans(miss=False), 150, 1.)
        np.testing.assert_array_equal(usual[0], with_option[0])
        np.testing.assert_array_equal(usual[1], with_option[1])

    def test_closed_gripper_reopens_and_tries_again(self):
        actions, commands = run(plans(miss=True), 150, 1.)
        self.assertEqual(int(np.flatnonzero(commands[:, L] < .025)[0]), CLOSE + 1)           # closes as before
        opened = np.flatnonzero(commands[CLOSE + 3:, L] > .025)
        self.assertTrue(len(opened) and opened[0] <= 8)                                       # within about 1 s of the close
        again = CLOSE + 3 + opened[0]
        self.assertTrue((commands[again:, L] < .025).any())                                   # the fresh plans close again
        self.assertTrue((commands[CLOSE + 5:, R] == 0).all())                                 # the right gripper is not affected
        # The left arm follows the plans made since the opening; the older ones (joint 1 = 0) no longer hold it back.
        self.assertLess(actions[again:again + 30, 1].min(), -.8)
        fixed, _ = run(plans(miss=False), 150, 1.)
        np.testing.assert_allclose(actions[:, 9:16], fixed[:, 9:16])                          # right arm: usual ensemble
        np.testing.assert_allclose(actions[:, 18:], fixed[:, 18:])                            # torque, tactile: usual ensemble

    def test_options(self):
        base = ['--ckpt_path', 'x.ckpt']
        self.assertIsNone(live.parse_args(base + ['--temporal-agg']).gripper_agg_weight)
        self.assertEqual(live.parse_args(base + ['--temporal-agg', '--binary-gripper', '--gripper-agg-weight', '1']).gripper_agg_weight, 1.)
        for bad in (['--binary-gripper', '--gripper-agg-weight', '1'], ['--temporal-agg', '--gripper-agg-weight', '1'],
                    ['--temporal-agg', '--binary-gripper', '--gripper-agg-weight', '-1']):
            with self.assertRaises(SystemExit):
                live.parse_args(base + bad)


if __name__ == '__main__':
    unittest.main()
