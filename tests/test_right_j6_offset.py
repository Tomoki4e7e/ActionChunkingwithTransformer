import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_xela as xela  # noqa: E402

J6, WIDTH = xela.RIGHT_J6, xela.RIGHT_WIDTH


def observation(width=0.05, torque=0.5):
    angles, torques = np.zeros(18), np.zeros(18)
    angles[WIDTH] = width
    torques[J6] = torque
    return angles, torques


class RightJ6OffsetTest(unittest.TestCase):
    def test_off_by_default(self):
        j6 = xela.RightJ6Offset(0.0)
        self.assertFalse(j6.enabled)
        self.assertEqual(j6.update(*observation(width=0.0, torque=9.0)), 0.0)
        self.assertIsNone(j6.released)

    def test_ramps_in_then_holds(self):
        j6 = xela.RightJ6Offset(5.0, ramp=4)
        got = [j6.update(*observation()) for _ in range(6)]
        np.testing.assert_allclose(np.rad2deg(got), [1.25, 2.5, 3.75, 5, 5, 5])

    def test_released_for_good_at_the_right_close(self):
        j6 = xela.RightJ6Offset(4.0, ramp=2)
        for _ in range(3):
            j6.update(*observation())
        got = [j6.update(*observation(width=0.03))] + [j6.update(*observation()) for _ in range(3)]
        np.testing.assert_allclose(np.rad2deg(got), [2, 0, 0, 0])   # reopening does not bring it back
        self.assertIn('closed', j6.released)

    def test_released_when_torque_leaves_the_range(self):
        for torque in (1.2, -0.1):
            j6 = xela.RightJ6Offset(4.0, ramp=1, torque_low=0.0, torque_high=1.0)
            self.assertAlmostEqual(j6.update(*observation()), np.deg2rad(4))
            self.assertEqual(j6.update(*observation(torque=torque)), 0.0)
            self.assertIn('torque', j6.released)

    def test_apply_touches_only_right_joint6_and_respects_limits(self):
        command = np.linspace(-1, 1, 18)
        out = xela.RightJ6Offset.apply(command, 0.1)
        np.testing.assert_allclose(out - command, np.eye(18)[J6] * 0.1)
        lower, upper = np.full(18, -2.0), np.full(18, 2.0)
        upper[J6] = command[J6] + 0.05
        out = xela.RightJ6Offset.apply(command, 0.1, lower, upper)
        self.assertAlmostEqual(out[J6], upper[J6])
        self.assertIs(type(out), np.ndarray)
        np.testing.assert_array_equal(command, np.linspace(-1, 1, 18))   # input not modified

    def test_parser_validates_and_mask_controllers_do_not_get_the_option(self):
        args = xela.parse_args(['--ckpt_path', 'a.ckpt'])
        self.assertEqual(args.right_j6_offset_deg, 0.0)
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a.ckpt', '--right-j6-offset-deg', '15'])
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a.ckpt', '--right-j6-offset-torque-range', '1', '0'])
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a.ckpt', '--right-j6-offset-deg', '5'], parser=xela.controller_parser())


class CommandGroupsTest(unittest.TestCase):
    def test_each_joint_goes_to_the_controller_that_owns_it(self):
        names = {topic: {xela.JOINT_NAMES[i] for i in idx} for topic, idx in xela.COMMAND_GROUPS.items()}
        self.assertEqual(names['/torobo/both_wrists_online_joint_impedance_controller/command'],
                         {f'{s}_arm/joint_{i}' for s in ('left', 'right') for i in (6, 7)})
        self.assertEqual(names['/torobo/both_arms_online_joint_trajectory_controller/command'],
                         {f'{s}_arm/joint_{i}' for s in ('left', 'right') for i in range(1, 6)})
        self.assertEqual(sorted(i for idx in xela.COMMAND_GROUPS.values() for i in idx), list(range(18)))


class RunStepsTest(unittest.TestCase):
    def run_steps(self, extra, widths):
        with TemporaryDirectory() as tmp:
            args = xela.parse_args(['--ckpt_path', 'a.ckpt', '--steps', str(len(widths)), '--output', tmp] + extra)
            frames = []
            for w in widths:
                angles, torque = observation(width=w)
                frames.append((np.zeros((240, 320, 3), np.uint8), angles, torque, np.zeros(180)))
            frames = iter(frames)
            obs = Mock()
            obs.snapshot.side_effect = lambda now, *_: ((now, now, *next(frames)), '')
            filters = Mock()
            filters.observe.side_effect = lambda a, t, touch: np.concatenate((a, t, touch))
            policy = Mock(aac=None)
            policy.step.side_effect = lambda rgb, state, step: (0, np.full(216, 0.1))
            commands = Mock(lower=np.full(18, -3.0), upper=np.full(18, 3.0))
            commands.send.side_effect = lambda target: target
            rospy = Mock()
            rospy.is_shutdown.return_value = False
            real_filter, xela.StateFilter = xela.StateFilter, lambda: filters
            try:
                xela.run_steps(rospy, args, policy, obs, commands)
            finally:
                xela.StateFilter = real_filter
            sent = np.array([c.args[0] for c in commands.send.call_args_list])
            with (Path(tmp) / 'inference.csv').open() as f:
                rows = list(csv.DictReader(f))
            return sent, rows

    def test_default_run_publishes_the_prediction_and_keeps_the_log_columns(self):
        sent, rows = self.run_steps([], [0.05] * 3)
        np.testing.assert_allclose(sent, 0.1)
        self.assertNotIn('right_j6_offset_rad', rows[0])

    def test_offset_run_adds_logs_and_releases(self):
        sent, rows = self.run_steps(['--right-j6-offset-deg', '5', '--right-j6-offset-ramp', '2'],
                                    [0.05, 0.05, 0.05, 0.03, 0.05])
        expect = np.deg2rad([2.5, 5, 5, 2.5, 0])
        np.testing.assert_allclose(sent[:, J6] - 0.1, expect, atol=1e-12)
        np.testing.assert_allclose(np.delete(sent, J6, axis=1), 0.1)
        np.testing.assert_allclose([float(r['right_j6_offset_rad']) for r in rows], expect, atol=1e-12)
        np.testing.assert_allclose([float(r['predicted_14']) for r in rows], 0.1)   # model output unchanged
        np.testing.assert_allclose([float(r['right_arm/joint_6']) for r in rows], 0.1 + expect)


if __name__ == '__main__':
    unittest.main()
