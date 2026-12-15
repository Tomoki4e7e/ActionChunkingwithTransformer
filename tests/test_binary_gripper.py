from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_control_ACT_xela as xela  # noqa: E402

L, R = xela.LEFT_WIDTH, xela.RIGHT_WIDTH


def play(left, observed=0.05, **kwargs):
    grippers = xela.BinaryGrippers(**kwargs)
    out, switches = [], []
    for t, width in enumerate(left):
        command = np.full(18, 0.3)
        command[L], command[R] = width, 0.05
        state = np.zeros(216)
        state[L], state[R] = observed, 0.05
        got, switched = grippers.apply(command, state)
        np.testing.assert_array_equal(np.delete(got, [L, R]), 0.3)      # arms untouched
        assert got[R] == 0.05                                           # the other gripper is independent
        out.append(got[L])
        switches += [(t, *s) for s in switched]
    return np.array(out), switches


class BinaryGrippersTest(unittest.TestCase):
    def test_slow_ramp_becomes_a_quick_close_at_the_threshold(self):
        ramp = np.linspace(0.05, 0.0, 33)
        out, switches = play(ramp)
        on = int(np.argmax(ramp < 0.025))
        np.testing.assert_allclose(out[:on], 0.05)
        np.testing.assert_allclose(out[on:on + 3], [0.05 * 2 / 3, 0.05 / 3, 0], atol=1e-12)
        np.testing.assert_allclose(out[on + 3:], 0, atol=1e-12)
        self.assertEqual(switches, [(on, 'left', True)])

    def test_hysteresis_then_reopen(self):
        out, switches = play([0.02, 0.026, 0.034, 0.026, 0.02, 0.036, 0.03, 0.03], steps=1)
        np.testing.assert_allclose(out, [0, 0, 0, 0, 0, 0.05, 0.05, 0.05])
        self.assertEqual(switches, [(0, 'left', True), (5, 'left', False)])

    def test_starts_from_the_observed_state(self):
        out, switches = play([0.03, 0.03], observed=0.0)     # between the thresholds: a closed gripper stays closed
        np.testing.assert_allclose(out, 0)
        self.assertEqual(switches, [])

    def test_parser(self):
        self.assertFalse(xela.parse_args(['--ckpt_path', 'a']).binary_gripper)
        for bad in (['--binary-gripper-close-below', '0.04'], ['--binary-gripper-steps', '0']):
            with self.assertRaises(SystemExit):
                xela.parse_args(['--ckpt_path', 'a'] + bad)
        with self.assertRaises(SystemExit):
            xela.parse_args(['--ckpt_path', 'a', '--binary-gripper'], parser=xela.controller_parser())


class RunStepsTest(unittest.TestCase):
    def test_run_publishes_binary_widths_and_logs_the_model_output(self):
        from test_right_j6_offset import RunStepsTest as Harness
        # The harness policy predicts 0.1 everywhere: both grippers are commanded to the open width.
        sent, rows = Harness('run_steps').run_steps(['--binary-gripper'], [0.05] * 3)
        np.testing.assert_allclose(sent[:, R], 0.05)
        np.testing.assert_allclose(sent[:, L], [0.05 / 3, 0.1 / 3, 0.05])     # observed closed (0) at the start
        np.testing.assert_allclose(np.delete(sent, [L, R], axis=1), 0.1)
        np.testing.assert_allclose([float(r['predicted_7']) for r in rows], 0.1)
        np.testing.assert_allclose([float(r['left_gripper/finger_joint']) for r in rows], sent[:, L])

    def test_existing_run_is_not_overwritten(self):
        with TemporaryDirectory() as tmp:
            for name in ('inference.csv', 'run.json'):
                (Path(tmp) / name).write_text('old')
            args = xela.parse_args(['--ckpt_path', 'a', '--output', tmp])
            with self.assertRaises(FileExistsError):
                xela.run_steps(Mock(), args, Mock(), Mock(), None)
            self.assertEqual((Path(tmp) / 'run.json').read_text(), 'old')


if __name__ == '__main__':
    unittest.main()
