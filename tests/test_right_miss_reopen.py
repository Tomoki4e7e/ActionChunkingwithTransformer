from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_control_ACT_xela as xela  # noqa: E402

R = xela.RIGHT_WIDTH
BASE = 1000.0


def play(reopen, frames):
    """frames: (observed width, taxel change, model width); returns the right commands and the events."""
    out, events = [], []
    for t, (width, change, model) in enumerate(frames):
        state = np.zeros(216)
        state[R] = width
        state[36:126] = BASE + change
        command = np.full(18, 0.3)
        command[R] = model
        got, event = reopen.apply(command, state, model)
        np.testing.assert_array_equal(np.delete(got, R), 0.3)       # only the right width may change
        out.append(got[R])
        events += [(t, event)] if event else []
    return np.array(out), events


class RightMissReopenTest(unittest.TestCase):
    def setUp(self):
        self.reopen = xela.RightMissReopen()
        self.contact = 8000 * self.reopen.reference
        self.open = [(0.05, 0.0, 0.05)] * 20
        self.miss = (0.0, self.contact, 0.0)

    def test_miss_opens_then_hands_back_when_the_model_agrees(self):
        frames = self.open + [self.miss] * 5 + [(0.05, 0.0, 0.0)] * 14 + [(0.05, 0.0, 0.05)] * 5
        out, events = play(self.reopen, frames)
        self.assertEqual(events, [(24, 'open'), (39, 'release')])
        np.testing.assert_allclose(out[20:24], 0)
        np.testing.assert_allclose(out[24:27], [0.05 / 3, 0.1 / 3, 0.05])
        np.testing.assert_allclose(out[27:], 0.05)

    def test_minimum_hold(self):
        _, events = play(self.reopen, self.open + [self.miss] * 5 + [(0.05, 0.0, 0.05)] * 20)
        self.assertEqual(events, [(24, 'open'), (34, 'release')])

    def test_timeout_returns_to_a_closed_command_without_a_jump(self):
        out, events = play(self.reopen, self.open + [self.miss] * 5 + [(0.05, 0.0, 0.0)] * 60)
        self.assertEqual(events, [(24, 'open'), (74, 'release')])
        np.testing.assert_allclose(out[73:78], [0.05, 0.1 / 3, 0.05 / 3, 0, 0], atol=1e-12)

    def test_real_grasp_no_contact_and_late_contact_do_not_open(self):
        other = np.roll(self.reopen.reference, 7)
        other = 20000 * (other - 0.5 * (other @ self.reopen.reference) * self.reopen.reference)
        self.assertLess(other @ self.reopen.reference / np.linalg.norm(other), 0.9)
        for frames in ([(0.0, other, 0.0)] * 40, [(0.0, 0.0, 0.0)] * 40, [(0.015, self.contact, 0.0)] * 40,
                       [self.miss] * 4 + [(0.0, 0.0, 0.0)] * 5, [(0.0, other, 0.0)] * 21 + [self.miss] * 20):
            out, events = play(xela.RightMissReopen(), self.open + frames)
            self.assertEqual(events, [])
            np.testing.assert_array_equal(out[20:], 0)

    def test_retry_limit(self):
        cycle = [self.miss] * 5 + [(0.05, 0.0, 0.05)] * 12
        _, events = play(xela.RightMissReopen(max_retries=2), self.open + cycle * 4)
        self.assertEqual([e for _, e in events], ['open', 'release'] * 2)

    def test_baseline_uses_open_frames_only(self):
        _, events = play(self.reopen, [self.miss] * 30 + self.open + [self.miss] * 5)
        self.assertEqual(events, [(54, 'open')])

    def test_parser(self):
        self.assertFalse(xela.parse_args(['--ckpt_path', 'a']).right_miss_reopen)
        for bad in (['--right-miss-cos', '1.5'], ['--right-miss-confirm', '0'], ['--right-miss-max-hold', '5'],
                    ['--right-miss-window', '2']):
            with self.assertRaises(SystemExit):
                xela.parse_args(['--ckpt_path', 'a'] + bad)
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a', '--right-miss-reopen'], parser=xela.controller_parser())


class ReturnArmTest(unittest.TestCase):
    LEFT, RIGHT = xela.RightMissReopen.ARMS['left'], xela.RightMissReopen.ARMS['right']

    def roll(self, frames, model, left_width=None, **kwargs):
        """model(t, steps since reset or None) -> (arm value, right width); returns commands, events."""
        reopen = xela.RightMissReopen(return_arm=True, **kwargs)
        contact = 8000 * reopen.reference
        out, events, reset = [], [], None
        for t, (width, touching) in enumerate(frames):
            state = np.zeros(216)
            state[R] = width
            state[36:126] = BASE + (contact if touching else 0)
            value, model_width = model(t, None if reset is None else t - reset)
            command = np.full(18, value)
            command[R] = model_width
            if left_width:
                command[xela.LEFT_WIDTH] = left_width(t)
            got, event = reopen.apply(command, state, model_width)
            out.append(got)
            if event:
                events.append((t, event))
            if event == 'returned':
                reset = t + 1
        return np.array(out), events

    def test_retraces_waits_and_hands_back_smoothly(self):
        # open until t=24 (last open step), closed 25-31, forced open at 29, observed open from 32
        frames = [(0.05, False)] * 25 + [(0.0, True)] * 7 + [(0.05, False)] * 50
        out, events = self.roll(frames, lambda t, s: (0.01 * t, 0.05 if t < 25 else 0.0) if s is None
                                else (0.5 + 0.01 * s, 0.05 if s >= 3 else 0.0))
        self.assertEqual(events, [(29, 'open'), (37, 'returned'), (41, 'release')])
        right, left = out[:, self.RIGHT][:, 0], out[:, self.LEFT][:, 0]
        np.testing.assert_allclose(right[:29], 0.01 * np.arange(29))
        np.testing.assert_allclose(right[29:32], 0.28)                      # waits until the gripper is open
        np.testing.assert_allclose(right[32:37], [0.28, 0.27, 0.26, 0.25, 0.24])
        np.testing.assert_allclose(right[37:42], 0.24)                      # waits, then starts from there
        np.testing.assert_allclose(left[:38], 0.01 * np.arange(38))         # left follows the model until the reset
        self.assertAlmostEqual(left[38], left[37])
        self.assertLess(np.abs(np.diff(out[:, :7], axis=0)).max(), 0.04)    # model jumps: left 0.13, right 0.29
        self.assertLess(np.abs(np.diff(out[:, self.RIGHT], axis=0)).max(), 0.04)
        np.testing.assert_allclose(right[61:], 0.5 + 0.01 * (np.arange(61, len(frames)) - 38))
        np.testing.assert_allclose(left[58:], 0.5 + 0.01 * (np.arange(58, len(frames)) - 38))

    def test_left_arm_returns_too_and_keeps_its_grip(self):
        frames = [(0.05, False)] * 25 + [(0.0, True)] * 7 + [(0.05, False)] * 50
        model = (lambda t, s: (0.01 * t, 0.05 if t < 25 else 0.0) if s is None
                 else (0.5 + 0.01 * s, 0.05 if s >= 3 else 0.0))
        out, events = self.roll(frames, model, left_width=lambda t: 0.0 if t < 30 else 0.05, return_left=True)
        self.assertEqual(events, [(29, 'open'), (37, 'returned'), (41, 'release')])
        np.testing.assert_array_equal(out[:, self.LEFT], out[:, self.RIGHT])        # same model value, same path
        np.testing.assert_allclose(out[29:42, 0], [.28, .28, .28, .28, .27, .26, .25, .24, .24, .24, .24, .24, .24])
        np.testing.assert_allclose(out[:41, xela.LEFT_WIDTH], 0)                    # the model asked to open at 30
        np.testing.assert_allclose(out[41:, xela.LEFT_WIDTH], 0.05)
        self.assertLess(np.abs(np.diff(out[:, self.LEFT], axis=0)).max(), 0.04)

    def test_arm_stays_put_when_the_gripper_does_not_open(self):
        frames = [(0.05, False)] * 25 + [(0.0, True)] * 40
        out, events = self.roll(frames, lambda t, s: (0.01 * t, 0.05 if t < 25 else 0.0))
        self.assertEqual(events, [(29, 'open')])
        np.testing.assert_allclose(out[29:, self.RIGHT], 0.28)

    def test_no_miss_changes_nothing(self):
        frames = [(0.05, False)] * 25 + [(0.0, False)] * 40
        out, events = self.roll(frames, lambda t, s: (0.01 * t, 0.05 if t < 25 else 0.0))
        self.assertEqual(events, [])
        np.testing.assert_array_equal(out[:, self.RIGHT], np.tile(0.01 * np.arange(65)[:, None], 7))

    def test_parser(self):
        self.assertTrue(xela.parse_args(['--ckpt_path', 'a', '--right-miss-reopen',
                                         '--right-miss-return-arm']).right_miss_return_arm)
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a', '--right-miss-return-arm'])
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a', '--right-miss-reopen', '--right-miss-return-left'])


class RunStepsTest(unittest.TestCase):
    def test_option_adds_log_columns_and_default_does_not(self):
        from test_right_j6_offset import RunStepsTest as Harness
        for extra in ([], ['--right-miss-reopen']):
            sent, rows = Harness('run_steps').run_steps(extra, [0.05] * 3)
            np.testing.assert_allclose(sent, 0.1)
            self.assertEqual('right_miss_hold' in rows[0], bool(extra))
            self.assertEqual(None in rows[0], False)


    def test_run_resets_the_policy_once_the_arm_is_back(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        contact = 8000 * xela.RightMissReopen().reference
        frames = []
        for width, touching in [(0.05, 0)] * 25 + [(0.0, 1)] * 7 + [(0.05, 0)] * 8:
            angles = np.zeros(18)
            angles[R] = width
            frames.append((np.zeros((240, 320, 3), np.uint8), angles, np.zeros(18),
                           np.concatenate((BASE + touching * contact, np.zeros(90)))))
        with TemporaryDirectory() as tmp:
            args = xela.parse_args(['--ckpt_path', 'a', '--steps', '40', '--output', tmp, '--right-miss-reopen',
                                    '--right-miss-return-arm'])
            stream, obs, filters = iter(frames), Mock(), Mock()
            obs.snapshot.side_effect = lambda now, *_: ((now, now, *next(stream)), '')
            filters.observe.side_effect = lambda a, t, touch: np.concatenate((a, t, touch))
            policy, calls = Mock(aac=None), []
            policy.step.side_effect = lambda rgb, state, step: (calls.append(step), (0, np.zeros(216)))[1]
            policy.reset.side_effect = lambda: calls.append('reset')
            commands = Mock(lower=np.full(18, -3.0), upper=np.full(18, 3.0))
            commands.send.side_effect = lambda target: target
            rospy = Mock()
            rospy.is_shutdown.return_value = False
            real_filter, xela.StateFilter = xela.StateFilter, lambda: filters
            try:
                xela.run_steps(rospy, args, policy, obs, commands)
            finally:
                xela.StateFilter = real_filter
        self.assertEqual(calls.count('reset'), 1)
        self.assertEqual(calls[calls.index('reset') - 1], 37)


if __name__ == '__main__':
    unittest.main()
