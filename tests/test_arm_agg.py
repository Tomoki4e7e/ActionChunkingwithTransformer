"""--arm-agg-weight of rt_control_ACT_armagg.py: only the arm joints change; without the option the program is rt_control_ACT_xela.py."""
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_armagg as armagg  # noqa: E402
import rt_control_ACT_xela as live  # noqa: E402

BASE = ['--ckpt_path', 'x.ckpt', '--temporal-agg', '--binary-gripper', '--gripper-agg-weight', '1']


def policy(cls, k=None):
    p = cls.__new__(cls)
    p.temporal_agg, p.agg_steps, p.agg_weight, p.num_queries = True, 1, .01, 50
    p.gripper_agg_weight, p.gripper_from, p.gripper_closed, p.arm_agg_weight = 1., {}, {}, k
    p.chunks, p.time, p.amean, p.astd = deque(), 0, np.zeros(216), np.ones(216)
    return p


def rollout(p, steps=160, seed=0):
    """Random plans; the grippers close at step 40, feel nothing and are planned open again from step 50 on (both hands)."""
    rng, state, out = np.random.default_rng(seed), np.zeros(216), []
    for t in range(steps):
        chunk = np.cumsum(rng.normal(0, .01, (50, 216)), 0)
        chunk[:, [7, 8, 16, 17]] = np.where((t + np.arange(50) >= 40) & (t < 50), 0., .05)[:, None]
        state[[7, 16]] = 0. if 41 <= t < 56 else .05
        p._query = lambda *a, chunk=chunk: (chunk, 50)
        out.append(p.step(None, state.copy())[1])
    return np.stack(out)


class ArmAgg(unittest.TestCase):
    def test_off_is_identical(self):
        self.assertTrue(np.array_equal(rollout(policy(live.ChunkPolicy)), rollout(policy(armagg.ArmAggPolicy))))

    def test_only_arms_change(self):
        a, b = rollout(policy(live.ChunkPolicy)), rollout(policy(armagg.ArmAggPolicy, .05))
        rest = np.setdiff1d(np.arange(216), armagg.ARMS)
        self.assertTrue(np.array_equal(a[:, rest], b[:, rest]))
        self.assertTrue((a[60:, armagg.ARMS] != b[60:, armagg.ARMS]).any(0).all())

    def test_weights_newest_first(self):
        p = policy(armagg.ArmAggPolicy, .05)
        for t in range(60):
            chunk = np.zeros((50, 216)); chunk[:, 0] = t; chunk[:, [7, 8, 16, 17]] = .05
            p._query = lambda *a, chunk=chunk: (chunk, 50)
            got = p.step(None, np.full(216, .05))[1][0]
        age = np.arange(50); w = np.exp(-.05 * age)
        self.assertAlmostEqual(got, float(w @ (59 - age) / w.sum()), places=9)

    def test_same_as_xela_sign(self):
        """K is --temporal-agg-weight -K for the arms."""
        q = policy(live.ChunkPolicy); q.agg_weight = -.05; q.gripper_agg_weight = None
        p = policy(armagg.ArmAggPolicy, .05)
        a, b = rollout(q, 40), rollout(p, 40)       # before any reopening
        np.testing.assert_allclose(a[:, armagg.ARMS], b[:, armagg.ARMS], atol=1e-12)

    def test_arguments(self):
        self.assertIsNone(armagg.parse_args(BASE).arm_agg_weight)
        args = armagg.parse_args(BASE + ['--arm-agg-weight', '0.05'])
        self.assertEqual((args.arm_agg_weight, args.gripper_agg_weight, args.temporal_agg_weight), (.05, 1., .01))
        self.assertIn('arm_agg_weight', vars(args))       # run_steps writes vars(args) into run.json
        plain = vars(live.parse_args(BASE)); mine = vars(armagg.parse_args(BASE)); mine.pop('arm_agg_weight')
        plain.pop('output'), mine.pop('output')           # default name = time of day
        self.assertEqual(plain, mine)
        self.assertEqual(armagg.parse_args(['--xela'] + BASE + ['--arm-agg-weight', '.05']).arm_agg_weight, .05)
        for bad in ('-0.05', '0.5', 'nan'):
            with self.assertRaises(SystemExit):
                armagg.parse_args(BASE + ['--arm-agg-weight=' + bad])
        with self.assertRaises(SystemExit):
            armagg.parse_args(['--ckpt_path', 'x', '--temporal-agg', '--arm-agg-weight', '.05'])


if __name__ == '__main__':
    unittest.main()
