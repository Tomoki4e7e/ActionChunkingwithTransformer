from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from grip_skin_survey import contact_strength, count_in, label_frames, near_gripper, runs


class GripSkinSurveyTest(unittest.TestCase):
    def test_runs_keep_only_long_enough(self):
        flags = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1], bool)
        self.assertEqual(runs(flags, 3), [(4, 7), (8, 11)])
        self.assertEqual(runs(flags, 2), [(1, 3), (4, 7), (8, 11)])
        self.assertEqual(runs(np.zeros(4, bool), 1), [])

    def test_labels(self):
        touch = np.array([False, True, True, True, True])
        foot = np.array([50, 50, 5, 30, 50])
        sock = np.array([0, 10, 5, 30, 60])
        self.assertEqual(list(label_frames(touch, foot, sock, min_px=20)),
                         ['no_touch', 'skin_candidate', 'touch_unknown', 'sock', 'sock'])

    def test_contact_strength_is_zero_at_baseline(self):
        x = np.full((8, 90), 100.0)
        x[6:, 0] += 3.0
        x[6:, 1] += 4.0
        np.testing.assert_allclose(contact_strength(x), [0] * 6 + [5, 5])

    def test_near_gripper_stays_on_its_half_and_frame(self):
        gripper = np.zeros((2, 10, 20), bool)
        gripper[0, 5, 2] = True       # image left, frame 0 only
        region = np.ones((2, 10, 20), bool)
        left, right = near_gripper(gripper, 'left', 1), near_gripper(gripper, 'right', 1)
        np.testing.assert_array_equal(count_in(left, region), [9, 0])
        np.testing.assert_array_equal(count_in(right, region), [0, 0])


if __name__ == '__main__':
    unittest.main()
