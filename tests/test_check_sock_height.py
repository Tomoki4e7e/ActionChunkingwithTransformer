import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from check_sock_height import equivalent_cm, judge, opening_xy, position

REF = {5.0: (59.0, 48.0, 68.0), 7.5: (45.0, 41.0, 50.0), 15.0: (23.0, 21.0, 24.0)}


class CheckSockHeightTest(unittest.TestCase):
    def test_verdicts_and_direction(self):
        self.assertEqual(judge(60.0, 5.0, REF, 3)[0], 'OK')
        self.assertEqual(judge(50.0, 5.0, REF, 3)[0], 'RANGE')
        verdict, text = judge(43.5, 5.0, REF, 3)
        self.assertEqual(verdict, 'NG')
        self.assertIn('手前', text.split('→')[1])          # too high in the image: move towards the robot
        self.assertIn('奥', judge(60.0, 7.5, REF, 3)[1].split('→')[1])

    def test_equivalent_position(self):
        self.assertEqual(equivalent_cm(52.0, REF), '約 6.2cm')
        self.assertIn('手前', equivalent_cm(70.0, REF))
        self.assertIn('奥', equivalent_cm(10.0, REF))

    def test_opening_is_the_sock_foot_border(self):
        sock, foot = np.zeros((240, 320), bool), np.zeros((240, 320), bool)
        foot[0:50, 120:160], sock[50:110, 120:160] = True, True
        x, y = opening_xy(sock, foot)
        self.assertAlmostEqual(y, 49.5, delta=1)
        self.assertAlmostEqual(x, 139.5, delta=1)
        self.assertIsNone(opening_xy(sock, np.zeros_like(foot)))

    def test_position_from_name(self):
        self.assertEqual(position('eval_ss16kbin_weight-0.05_normal_12.5cm_01'), 12.5)
        self.assertIsNone(position('act_xela_x'))


if __name__ == '__main__':
    unittest.main()
