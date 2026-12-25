from collections import deque
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/selector_collection')]
import check_run  # noqa: E402
import rt_control_ACT_collect as col  # noqa: E402
import rt_control_ACT_xela as xela  # noqa: E402

A = col.ARMS


class Policy(col.CandidatePolicy):
    """The real ensembling and candidates on made-up plans (no network)."""

    def __init__(self, seed=0, wild=1.0, bad=(), slow=()):
        self.num_queries, self.length, self.temporal_agg, self.agg_weight, self.agg_steps = 50, 50, True, .01, 1
        self.pending, self.chunks, self.gripper_from, self.gripper_closed, self.time = deque(), deque(), {}, {}, 0
        self.amean, self.astd = np.zeros(216), np.ones(216)
        self.rng, self.wild, self.bad, self.slow, self.calls = np.random.default_rng(seed), wild, bad, slow, -1

    def _normalized_chunk(self, rgb, state):
        self.calls += 1
        if self.calls in self.bad:
            raise ValueError('Nonfinite or unexpected ACT prediction')
        if self.calls in self.slow:
            time.sleep(.12)
        out = np.repeat(self.rng.normal(0, self.wild * np.deg2rad(5), (1, 216)), 50, 0)
        if self.calls == 0 and self.wild < 10:      # start at the pose, as the real model does
            out *= .1
        out[:, [7, 16]] = self.rng.choice([0., .05], (1, 2))
        return out.astype(np.float32)


class Frames:
    def __init__(self, stale=(), age=0.):
        self.n, self.stale, self.age = -1, stale, age

    def snapshot(self, now, max_age, last):
        self.n += 1
        if self.n in self.stale:
            return None, 'can0 stale (0.60s)'
        return (now, now - self.age, np.zeros((240, 320, 3), np.uint8), np.r_[np.zeros(7), .05, .025, np.zeros(7), .05, .025], np.zeros(18), np.zeros(180)), None


class Sender:
    lower, upper = np.full(18, -3.), np.full(18, 3.)

    def __init__(self):
        self.sent = []

    def send(self, target):
        target = target.copy(); target[[8, 17]] = target[[7, 16]] / 2; self.sent.append(target); return target


class Keys(col.Keys):
    usable = False

    def __init__(self, at=None):
        super().__init__(); self.at, self.n = at or {}, -1

    def poll(self):
        self.n += 1; return self.at.get(self.n, '')


def play(tmp, policy, frames=None, keys=None, sender='yes', steps=300, extra=()):
    args = col.parse_args(['--ckpt_path', 'x', '--selector-seed', '3', '--steps', str(steps), '--output', str(Path(tmp) / 'run'), *extra, *(['--execute'] if sender else [])])
    ros, com = mock.Mock(), Sender() if sender else None; ros.is_shutdown.return_value = False
    col.collect_steps(ros, args, policy, frames or Frames(), com, keys=keys or Keys())
    s, n = check_run.table(args.output / 'selector.csv'); return s, n, com, args.output


class LimiterTest(unittest.TestCase):
    def test_limits_hold_for_any_plans(self):
        rng = np.random.default_rng(0)
        for trial in range(30):
            lim, average, last = col.ArmLimiter(), rng.normal(0, .5, 18), None
            for t in range(200):
                average = average + np.deg2rad(rng.normal(0, .5 if trial < 20 else 3, 18))
                choice = 'avg' if t % 20 < 10 else col.NAMES[(t // 20) % 5]
                got, masks = lim.apply(average, choice, average + rng.normal(0, 1, 18), np.full(18, -9.), np.full(18, 9.))
                self.assertLessEqual(np.rad2deg(np.abs(lim.deviation)).max(), 2 + 1e-9)
                np.testing.assert_array_equal(got[[7, 8, 16, 17]], average[[7, 8, 16, 17]])
                if last is not None:
                    self.assertLessEqual(np.rad2deg(np.abs(got - last)[A]).max(), 2 + 1e-9)
                if masks[1] == 0:
                    self.assertLessEqual(np.rad2deg(np.abs(got - average)[A]).max(), 2 + 1e-9)
                lim.commit(got); last = got

    def test_blend_in_and_out(self):
        lim, zero = col.ArmLimiter(), np.zeros(18); far = np.ones(18); got = []
        for choice in ['avg'] * 2 + ['newest'] * 5 + ['avg'] * 4:
            c, _ = lim.apply(zero, choice, far); lim.commit(c); got.append(np.rad2deg(c[0]))
        np.testing.assert_allclose(got, [0, 0, 2 / 3, 4 / 3, 2, 2, 2, 4 / 3, 2 / 3, 0, 0], atol=1e-12)

    def test_joint_range(self):
        lim = col.ArmLimiter(); c, m = lim.apply(np.zeros(18), 'newest', np.ones(18), np.full(18, -1.), np.full(18, .005)); self.assertLessEqual(c[A].max(), .005); self.assertNotEqual(m[2], 0)


class ScheduleTest(unittest.TestCase):
    def test_seeded_and_probabilities(self):
        a = col.Schedule(5, 200000); self.assertEqual(a.blocks, col.Schedule(5, 200000).blocks); self.assertEqual(a.blocks[:60], col.Schedule(5, 600).blocks)
        for name in col.NAMES: self.assertAlmostEqual(a.blocks.count(name) / len(a.blocks), .06, delta=.006)
        self.assertAlmostEqual(a.chance('avg') + 5 * a.chance('newest'), 1); self.assertEqual(set(col.Schedule(5, 600, probability=0).blocks), {'avg'})


class LoopTest(unittest.TestCase):
    def test_average_only_is_the_unchanged_controller(self):
        with TemporaryDirectory() as tmp:
            _, n, com, _ = play(tmp, Policy(1, .2), extra=['--vary-prob', '0']); base, grip, state = Policy(1, .2), xela.BinaryGrippers(), np.zeros(216); state[[7, 16]] = .05
            for t in range(n):
                _, p = xela.ChunkPolicy.step(base, None, state, t); want, _ = grip.apply(p[:18], state); np.testing.assert_array_equal(np.delete(com.sent[t], [8, 17]), np.delete(want, [8, 17]))

    def test_varied_run_log_limits_and_check(self):
        with TemporaryDirectory() as tmp:
            s, n, com, out = play(tmp, Policy(2, .5)); self.assertEqual(n, 300)
            self.assertEqual(set(s['executed'][:50]), {'avg'}); self.assertGreaterEqual(len(set(s['executed'])), 3); self.assertEqual(s['executed'][50:], s['scheduled'][50:])
            self.assertLessEqual(np.rad2deg(np.abs(np.diff(np.array(com.sent)[:, A], axis=0))).max(), 2 + 1e-9)
            bad, _ = check_run.check(out); self.assertEqual(bad, [])
            raw = np.fromfile(out / 'chunks.f32', np.float32); raw[200 * 50 * 216] += .01; raw.tofile(out / 'chunks.f32'); self.assertTrue(check_run.check(out)[0])       # a damaged plan is found
            with self.assertRaises(FileExistsError): play(tmp, Policy(2))

    def varied_block(self, first=6):
        return next(b for b, c in enumerate(col.Schedule(3, 300).blocks) if b >= first and c != 'avg')

    def test_nonfinite_plan_holds_and_returns_to_average(self):
        with TemporaryDirectory() as tmp:
            t = self.varied_block() * 10 + 4; s, n, com, out = play(tmp, Policy(4, .5, bad=(t,)))
            self.assertEqual(s['reason'][t], 'nonfinite'); np.testing.assert_array_equal(com.sent[t], com.sent[t - 1]); self.assertEqual(set(s['executed'][t:t + 6]), {'avg'}); self.assertNotEqual(s['executed'][t - 1], 'avg'); self.assertTrue(np.isfinite(com.sent).all())
            self.assertEqual(check_run.check(out)[0], [])

    def test_repeated_faults_stop_the_run(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'in a row'): play(tmp, Policy(4, .5, bad=range(100, 200)))

    def test_late_observation_holds(self):
        with TemporaryDirectory() as tmp:
            t = self.varied_block() * 10 + 4; s, _, com, _ = play(tmp, Policy(4, .5, slow=(t,)), extra=['--max-age', '0.1']); self.assertEqual(s['reason'][t], 'late'); np.testing.assert_array_equal(com.sent[t], com.sent[t - 1]); self.assertEqual(s['executed'][t + 1], 'avg')

    def test_missing_input_sends_nothing_and_ends_the_block(self):
        with TemporaryDirectory() as tmp:
            t = self.varied_block() * 10 + 4; s, n, com, _ = play(tmp, Policy(4, .5), Frames(stale=(29 + t,))); self.assertEqual(len(com.sent), n); self.assertEqual(s['reason'][t], 'input'); self.assertEqual(set(s['executed'][t:(t // 10 + 1) * 10]), {'avg'})

    def test_gap_ends_the_block(self):
        with TemporaryDirectory() as tmp, mock.patch.object(col, 'GAP_LIMIT', .1):
            t = self.varied_block() * 10 + 4; s, *_ = play(tmp, Policy(4, .5, slow=(t - 1,))); self.assertEqual(s['reason'][t], 'gap'); self.assertEqual(s['executed'][t], 'avg')

    def test_keys(self):
        with TemporaryDirectory() as tmp:
            t = self.varied_block() * 10 + 4; s, n, com, _ = play(tmp, Policy(4, .5), keys=Keys({29 + t: 'a', 29 + 250: 'q'})); self.assertEqual(n, 250); self.assertEqual(len(com.sent), 250); self.assertEqual(set(s['executed'][t:]), {'avg'}); self.assertEqual(set(s['reason'][t:]), {'key'})
            avg = check_run.block(s, 'avg'); dev = np.rad2deg(np.abs(check_run.block(s, 'before_cap') - avg)[:, A]).max(1); self.assertLess(dev[t + 2:].max(), 1e-9)

    def test_dry_run_publishes_nothing(self):
        with TemporaryDirectory() as tmp: s, _, com, out = play(tmp, Policy(4, .5), sender=None); self.assertIsNone(com); self.assertEqual(set(s['published']), {'0'}); self.assertEqual(check_run.check(out)[0], [])

    def test_first_command_far_from_the_pose(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'First command'): play(tmp, Policy(4, 20))


class OptionsTest(unittest.TestCase):
    def test_limits_cannot_be_loosened(self):
        base = ['--ckpt_path', 'x', '--selector-seed', '1']; self.assertFalse(col.parse_args(base).execute)
        for extra in (['--arm-limit-deg', '3'], ['--step-cap-deg', '5'], ['--gripper-agg-weight', '1'], ['--max-age', '2'], ['--temporal-agg-weight', '.1'], ['--control_freq', '20']):
            with self.subTest(extra), self.assertRaises(SystemExit), mock.patch('sys.stderr'): col.parse_args(base + extra)

    def test_execute_needs_a_terminal(self):
        got = subprocess.run([sys.executable, str(ROOT / 'src/rt_control_ACT_collect.py'), '--ckpt_path', 'x', '--selector-seed', '1', '--execute'], stdin=subprocess.DEVNULL, capture_output=True, text=True); self.assertNotEqual(got.returncode, 0); self.assertIn('interactive terminal', got.stderr)

    def test_keys_from_a_terminal(self):
        import os, pty
        a, b = pty.openpty()
        with os.fdopen(b, 'r') as tty_, col.Keys(tty_) as keys: self.assertEqual(keys.poll(), ''); os.write(a, b'Aq'); time.sleep(.05); self.assertEqual(keys.poll(), 'aq')
        os.close(a)


if __name__ == '__main__':
    unittest.main()
