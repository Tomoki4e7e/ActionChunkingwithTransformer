from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parent)]
from scene_shift import SceneShiftConfig
from scene_shift_near import NearSceneShift, NearShiftConfig, TOUCH
from test_scene_shift import write_fit, scene


def states(T=80, left=30, right=60):
    s = np.zeros((T, 216))
    for g, c in ((7, left), (16, right)):
        s[:, g] = np.clip(.05 - .01 * (np.arange(T) - c + 2), 0, .05)      # starts to move at c-2, < .035 at c
    s[:, :7] = np.arange(T)[:, None] * .01
    s[:, 9:16] = -np.arange(T)[:, None] * .01
    for h, c in (('left', left), ('right', right)):
        s[:, TOUCH[h]] = np.maximum(0, np.arange(T) - (c - 6))[:, None]     # touch from 6 steps before the close
    return s


class NearTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        fit = Path(self.tmp.name) / 'fit.npz'
        write_fit(fit)
        self.near = NearSceneShift(NearShiftConfig(fit=str(fit), p=1., dx=20, dy=23, margin=0))
        self.K = self.near.K

    def tearDown(self):
        self.tmp.cleanup()

    def test_config(self):
        n = NearSceneShift(SceneShiftConfig(fit=self.near.config.fit, p=.3))
        self.assertEqual((n.config.dx, n.config.p, n.config.dy), (20., .3, 6.))

    def test_plan(self):
        s = states()
        d, h, t = self.near.plan(s, 25)
        self.assertEqual((h, t['onset']), ([], {'left': 3, 'right': 33}))
        self.assertTrue((t['neutral']['left'] == -s[25, TOUCH['left']]).all())
        self.assertNotIn('right', t['neutral'])
        self.assertLessEqual((d[0] / 20) ** 2 + (d[1] / 23) ** 2, 1 + 1e-9)
        self.assertIsNone(self.near.plan(s, 28))        # closing motion runs
        self.assertIsNone(self.near.plan(s, 70))        # both hold
        self.near.config.p = 0.
        self.assertIsNone(self.near.plan(s, 25))

    def test_near_targets(self):
        s = states(); a = 25; shift = np.array([14., 0.])
        t = dict(onset={'left': 3, 'right': 33}, neutral={'left': -1. - s[a, TOUCH['left']]})
        o, x = self.near.relabel(s[a], s[a + 1:a + 51], shift, [], t)
        D = 7                                             # 14 px / 1.4 = 10 steps, 3 were left
        self.assertEqual(self.near.delay(shift, t['onset']), D)
        self.assertEqual(len(x), 50)
        np.testing.assert_array_equal(o[:18], s[a, :18])  # the free hand itself does not move
        np.testing.assert_array_equal(o[TOUCH['left']], -1)
        first = lambda w: int(np.argmax(w < .0499)) + 1
        self.assertEqual(first(x[:, 7]), first(s[a + 1:, 7]) + D)
        self.assertEqual(first(x[:, 16]), first(s[a + 1:, 16]) + D)
        np.testing.assert_allclose(x[9, :7], s[a + 3, :7] + self.K['left'] @ shift)       # arrived when the closing starts
        np.testing.assert_allclose(x[10:, :7], s[a + 4:a + 44, :7] + self.K['left'] @ shift)
        np.testing.assert_allclose(x[0, :7], s[a, :7] + self.K['left'] @ shift / 10)      # moves from the first step
        self.assertTrue((x[:7, TOUCH['left']] == -1).all())
        np.testing.assert_allclose(x[7:, TOUCH['left']], s[a + 1:a + 44, TOUCH['left']])
        np.testing.assert_allclose(x[7:, 9:16] - s[a + 1:a + 44, 9:16], np.minimum(1, np.arange(8, 51) / 40)[:, None] * (self.K['right'] @ shift))

    def test_far_and_holding(self):
        s = states(); a = 40; shift = np.array([6., 8.]); t = dict(onset={'right': 18}, neutral={})
        o, x = self.near.relabel(s[a], s[a + 1:a + 51], shift, ['left'], t)
        self.assertEqual(len(x), 39)                      # 5 steps needed, 18 left: nothing is delayed
        np.testing.assert_allclose(o[:7] - s[a, :7], self.K['left'] @ shift)
        np.testing.assert_allclose(x[:, :7] - s[a + 1:, :7], np.tile(self.K['left'] @ shift, (39, 1)))
        np.testing.assert_array_equal(x[:, 16:], s[a + 1:, 16:])
        o, x = self.near.relabel(s[a], s[a + 1:a + 51], np.array([20., 0.]) * 2, ['left'], dict(onset={'right': 12}, neutral={}))
        self.assertEqual(len(x), 47)
        self.assertTrue((np.abs(np.diff(x[:, 9:16], axis=0)) < .01 + np.abs(self.K['right'] @ [40., 0]).max() / 20 + 1e-9).all())

    def test_edit(self):
        image, masks = scene()
        self.near.swing = False
        a, _ = self.near.edit(image, masks, np.array([4., 0.]), [])
        self.near.swing = True
        b, m = self.near.edit(image, masks, np.array([4., 0.]), [])
        self.assertTrue(m['garment'][20:30, 31:34].all())
        self.assertTrue(m['body'][0, 29:33].all() and not m['body'][0, 36])      # stays at the border
        self.assertTrue(m['body'][19, 33:38].all())
        np.testing.assert_array_equal(a[24:28, 50:64], b[24:28, 50:64])
        import scene_shift
        self.assertEqual(scene_shift._shift.__module__, 'scene_shift')


if __name__ == '__main__':
    unittest.main()
