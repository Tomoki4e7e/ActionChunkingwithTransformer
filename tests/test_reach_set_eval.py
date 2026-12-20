from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reach_set_eval import bootstrap_gain, contact_label, frames, left_scene


def unit(seed):
    v = np.random.default_rng(seed).normal(size=90)
    return v / np.linalg.norm(v)


def episode(contact_of_frame, length=200, close=50, reopen=None):
    """216-d states: left gripper closes at `close`; left contact (90,) per frame from contact_of_frame(t)."""
    states = np.zeros((length, 216))
    states[:, 126:216] = 34000.
    states[:, 7] = .05
    states[close:, 7] = 0.
    if reopen is not None:
        states[reopen:, 7] = .05
    for t in range(close, length):
        states[t, 126:216] += contact_of_frame(t)
    return states


class ReachSetEvalTest(unittest.TestCase):
    def setUp(self):
        self.pattern, self.other = unit(0), unit(1)

    def test_contact_label(self):
        self.assertEqual(contact_label(1000 * self.other, self.pattern), 'none')
        self.assertEqual(contact_label(5000 * self.pattern, self.pattern), 'empty')
        self.assertEqual(contact_label(3000 * self.other, self.pattern), 'light')
        self.assertEqual(contact_label(9000 * self.other, self.pattern), 'grasp')

    def test_lasting_grasp_is_firm_and_empty_close_is_weak(self):
        self.assertEqual(left_scene(episode(lambda t: 9000 * self.other), 50, self.pattern, 20), ('firm', 'grasp'))
        self.assertEqual(left_scene(episode(lambda t: 5000 * self.pattern), 50, self.pattern, 20), ('weak', 'empty'))
        self.assertEqual(left_scene(episode(lambda t: 2500 * self.other), 50, self.pattern, 20), ('weak', 'light'))

    def test_grasp_that_slips_or_reopens_is_in_neither_set(self):
        slip = episode(lambda t: 9000 * self.other if t < 90 else 5000 * self.pattern)
        self.assertEqual(left_scene(slip, 50, self.pattern, 20), (None, 'grasp'))
        reopened = episode(lambda t: 9000 * self.other, reopen=100)
        self.assertEqual(left_scene(reopened, 50, self.pattern, 20), (None, 'grasp'))
        self.assertEqual(left_scene(episode(lambda t: 9000 * self.other, length=70), 50, self.pattern, 20), (None, None))

    def test_frames_stop_before_the_right_close(self):
        self.assertEqual(frames('firm', 50, 70, 300), [50, 53, 56, 59, 62])
        self.assertEqual(frames('firm', 50, -1, 300)[-1], 140)
        self.assertEqual(frames('weak', 50, 70, 300), [58, 61, 64])
        self.assertTrue(all(t < 99 for t in frames('firm', 50, -1, 100)))

    def test_gain_is_one_for_the_demo_slope(self):
        pos = np.repeat([5., 7.5, 10., 12.5, 15.], 4)
        gain, low, high = bootstrap_gain(pos, (pos - 5) / 10, n=200)
        self.assertAlmostEqual(gain, 1.0)
        self.assertLessEqual(low, 1.0 + 1e-9)
        self.assertGreaterEqual(high, 1.0 - 1e-9)
        self.assertTrue(np.isnan(bootstrap_gain([5., 5.], [0., .1])[0]))


if __name__ == '__main__':
    unittest.main()
