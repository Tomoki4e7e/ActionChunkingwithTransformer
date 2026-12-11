from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gating_eval import grasp_onset, summarize


def row(rel, base, first, onset_img=50.0, state=50.0, observed=50.0, episode='e', gripper='left'):
    return {'checkpoint': 'c', 'episode': episode, 'gripper': gripper, 'rel': rel, 'observed_mm': observed,
            'base_mm': base, 'img_first_mm': first, 'img_back_mm': first, 'img_onset_mm': onset_img,
            'state_first_mm': state, 'img_first_arm_deg': 1.0, 'state_first_arm_deg': 3.0}


class GatingEvalTest(unittest.TestCase):
    def test_onset_needs_an_open_gripper_first(self):
        self.assertEqual(grasp_onset(np.array([50, 50, 30, 20, 0])), 3)
        self.assertEqual(grasp_onset(np.array([10, 10, 50, 20])), 3)   # closed at the start is not an onset
        self.assertIsNone(grasp_onset(np.array([50, 45, 30, 30])))

    def test_veto_trigger_and_lead(self):
        rows = [row(-20, 50, 50, onset_img=10),   # early, image alone triggers
                row(-12, 50, 50, onset_img=50),   # early, no trigger
                row(-4, 10, 50),                  # decision, vetoed by the far image
                row(-2, 10, 10),                  # decision, not vetoed
                row(0, 0, 0, observed=20)]        # gripper already closing: not a decision
        s = [e for e in summarize(rows, trigger_gap=10) if e['gripper'] == 'left'][0]
        self.assertEqual(s['decisions'], 2)
        self.assertEqual(s['veto_first'], 0.5)
        self.assertEqual(s['state_veto'], 1.0)
        self.assertEqual(s['trigger'], 0.5)
        self.assertEqual(s['lead_mean'], -4)
        self.assertEqual(s['no_close'], 0)


if __name__ == '__main__':
    unittest.main()
