import json
import os
import pty
import sys
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT / 'analysis/hand_switch')]
import rt_control_ACT_handswitch as hs  # noqa: E402
from summary import summary  # noqa: E402
from test_selector_collection import Frames, Keys, Sender  # noqa: E402

BASE = ['--ckpt_path', 'x', '--temporal-agg', '--binary-gripper']
A = hs.ARMS


class Policy(hs.HandSwitchPolicy):
    """The real step code on made-up plans (no network)."""

    def __init__(self, args, seed=0, wild=5.):
        self.num_queries, self.length, self.temporal_agg, self.agg_weight, self.agg_steps = 50, 50, True, .01, 1
        self.pending, self.chunks, self.gripper_from, self.gripper_closed, self.time = deque(), deque(), {}, {}, 0
        self.amean, self.astd = np.zeros(216), np.ones(216)
        self.rng, self.wild, self.options = np.random.default_rng(seed), wild, args
        self.set_up()

    def _normalized_chunk(self, rgb, state):
        return np.repeat(self.rng.normal(0, np.deg2rad(self.wild), (1, 216)), 50, 0)


def play(tmp, mode, at, steps=200, frames=None, wild=5., keys=None, execute=True):
    args = hs.parse_args([*BASE, '--switch-mode', mode, '--steps', str(steps), '--output', f'{tmp}/{mode}'] + ['--execute'] * execute)
    ros, sender = mock.Mock(), Sender() if execute else None
    ros.is_shutdown.return_value = False
    hs.run_steps(ros, args, Policy(args, wild=wild), frames or Frames(), sender, keys=keys or Keys(at))
    return np.genfromtxt(args.output / 'switch.csv', delimiter=',', names=True), sender, args.output


class WeightTest(unittest.TestCase):
    def test_normal_new_and_back(self):
        s, q = hs.HandSwitch(.01, .2, 5), np.arange(51, 101)
        old = np.exp(-.01 * np.arange(50))
        np.testing.assert_allclose(s.weights(q, 100, s.advance()), old / old.sum())
        self.assertTrue(s.press(True, 100)); self.assertFalse(s.press(True, 101))
        levels = [s.advance() for _ in range(7)]
        self.assertEqual(levels, [.2, .4, .6, .8, 1, 1, 1])
        w = s.weights(q, 100, 1)
        self.assertAlmostEqual(w[-1] / w[-2], np.exp(.2)); self.assertAlmostEqual(w.sum(), 1)
        s.press(False, 120)
        for _ in range(5):
            level = s.advance()
        w = s.weights(np.arange(76, 126), 125, level)
        self.assertEqual((level, (w[:24] == 0).all(), (w[24:] > 0).all()), (0, True, True))   # none from before key 1

    def test_newest_only_and_reset(self):
        s = hs.HandSwitch(.01, np.inf, 5); s.press(True, 9)
        np.testing.assert_array_equal(s.weights([7, 8, 9], 9, 1), [0, 0, 1])
        s.press(False, 12); s.reset()
        self.assertEqual((s.floor, s.count, s.on), (0, 0, False))


class LoopTest(unittest.TestCase):
    def test_record_equals_the_run_without_keys_and_switch_differs_only_after_the_key(self):
        with TemporaryDirectory() as a, TemporaryDirectory() as b, TemporaryDirectory() as c:
            none = play(a, 'switch', {})[1].sent
            record, sent, _ = play(b, 'record', {100: '1', 130: '0'})
            switch, moved, _ = play(c, 'switch', {100: '1', 130: '0'})
        np.testing.assert_array_equal(none, sent.sent)
        np.testing.assert_array_equal(none[:100], moved.sent[:100])
        self.assertTrue((np.abs(np.array(none) - moved.sent)[101:130][:, A].max(1) > 0).all())
        for log in (record, switch):
            self.assertEqual((log['on'].sum(), log['on'][100], log['on'][130]), (30, 1, 0))
        np.testing.assert_allclose(np.stack([switch[f'command_{i}'] for i in A], 1), np.array(moved.sent)[:, A], atol=1e-9)   # the log is what was sent

    def test_cap_holds_for_wild_plans_and_over_a_gap(self):
        frames = Frames(stale=range(110, 130))
        with TemporaryDirectory() as tmp:
            log, sender, _ = play(tmp, 'switch', {60: '1', 90: '0', 150: '1'}, frames=frames, wild=60.)
        change = np.abs(np.diff(np.array(sender.sent)[:, A], axis=0)).max()
        self.assertLessEqual(np.rad2deg(change), 2 + 1e-6)
        self.assertGreater(log['capped_joints'].max(), 0)

    def test_summary_and_dry_run_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            _, _, out = play(tmp, 'switch', {60: '1', 90: '0', 120: '10'}, execute=False)
            rows = summary(out)
            self.assertEqual([(r['key1'], r['key0']) for r in rows], [(60, 90), (120, 120)])
            self.assertEqual(json.loads((out / 'run.json').read_text())['switch_mode'], 'switch')
            with self.assertRaises(FileExistsError):
                play(tmp, 'switch', {})

    def test_keys_from_a_real_terminal(self):
        master, slave = pty.openpty()
        with os.fdopen(slave) as stream, hs.Keys(stream) as keys:
            self.assertTrue(keys.usable)
            os.write(master, b'1x0')
            import time; time.sleep(.05)
            self.assertEqual(keys.poll(), '1x0')
        os.close(master)


class OptionsTest(unittest.TestCase):
    def test_refused(self):
        for extra in ([], ['--switch-mode', 'switch', '--gripper-agg-weight', '1'], ['--switch-mode', 'switch', '--step-cap-deg', '3'],
                      ['--switch-mode', 'switch', '--switch-weight', 'nan'], ['--switch-mode', 'switch', '--temporal-agg-weight', '.05']):
            with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
                hs.parse_args(BASE + extra)


if __name__ == '__main__':
    unittest.main()
