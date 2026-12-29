"""Re-reach state machine, weights and the A / B / C arm commands (src/rereach.py, src/rt_control_ACT_rereach.py)."""
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_rereach as program  # noqa: E402
import rt_control_ACT_xela as live  # noqa: E402
from rereach import ContactModel, HandState, RereachArms, mix_weights  # noqa: E402

LEFT, RIGHT = slice(0, 7), slice(9, 16)


def contact_model():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'c.npz'
        grid = np.linspace(0, .05, 11)
        curve = np.where(grid < .025, 1.5, 0.)
        np.savez(path, width_grid=grid, **{f'{s}_{k}': v for s in ('left', 'right') for k, v in
                                          (('expected', curve), ('miss_above', 1.), ('grasp_below', .5))})
        return ContactModel(path, np.ones(216))


class Scorer:
    def __init__(self, error=0., reject=()):
        self.error, self.reject_steps, self.steps = error, set(reject), []

    def reset(self):
        self.steps = []

    def observe(self, t, rgb, state):
        self.steps.append(t)

    def errors(self, t, side, candidates):
        self.asked = [s for s, _ in candidates]
        return np.full(len(candidates), self.error), np.array([s in self.reject_steps for s in self.asked], bool)


def policy(cls, mode=None, scorer=None, **options):
    p = cls.__new__(cls)
    p.temporal_agg, p.agg_steps, p.agg_weight, p.num_queries = True, 1, .01, 50
    p.gripper_agg_weight, p.gripper_from, p.gripper_closed = 1., {}, {}
    p.pending, p.chunks, p.time, p.amean, p.astd = deque(), deque(), 0, np.zeros(216), np.ones(216)
    if mode:
        p.rereach = RereachArms(mode, contact_model(), scorer, **options)
    return p


# right hand: closes at 40 on nothing, open 56-79, closes at 80, holds from 82 on
def rollout(p, steps=140, second_contact=2., seed=0):
    rng, out, logs = np.random.default_rng(seed), [], []
    if getattr(p, 'rereach', None) is not None:
        step = p.rereach.step
        p.rereach.step = lambda *a, **k: (lambda r: (logs.append(r[1]), r)[1])(step(*a, **k))
    for t in range(steps):
        chunk = np.cumsum(rng.normal(0, .01, (50, 216)), 0)
        chunk[:, [7, 8, 16, 17]] = .05
        state = np.zeros(216)
        state[[7, 16]] = .05
        if 40 <= t < 56 or t >= 80:
            state[16] = 0.
            chunk[:, [16, 17]] = .05 if 48 <= t < 80 else 0.
        if t >= 82:
            state[36:126] = second_contact
        p._query = lambda *a, chunk=chunk: (chunk, 50)
        p.last_chunk = chunk
        out.append((p.step(None, state)[1], chunk[0]))
    return np.stack([a for a, _ in out]), np.stack([b for _, b in out]), logs


class Weights(unittest.TestCase):
    def test_cap_and_formula(self):
        w, last = mix_weights([0., 1., np.nan, np.inf], .3)
        r = np.array([1, np.exp(-1), 0, 0])
        np.testing.assert_allclose(w, .3 * r / r.sum())
        self.assertAlmostEqual(last, .7)
        w, last = mix_weights([2.], .3)
        self.assertAlmostEqual(w[0], .3 * np.exp(-2))
        self.assertAlmostEqual(last + w.sum(), 1)

    def test_nothing_usable_is_newest_only(self):
        for e in ([], [np.nan], [np.inf, np.nan]):
            self.assertEqual(mix_weights(e, .3)[1], 1.)

    def test_limits(self):
        with self.assertRaises(ValueError):
            mix_weights([0.], .5)
        with self.assertRaises(ValueError):
            mix_weights([-.1], .3)


class Hand(unittest.TestCase):
    def run_hand(self, widths, shortages):
        hand = HandState(1., .5)
        return hand, [hand.observe(t, w, s) for t, (w, s) in enumerate(zip(widths, shortages))]

    def test_strong_contact_is_no_miss(self):
        _, events = self.run_hand([.05] * 3 + [0.] * 20, [0.] * 3 + [-5.] * 20)
        self.assertEqual(set(events), {None})

    def test_open_hand_is_never_judged(self):
        _, events = self.run_hand([.05] * 30, [9.] * 30)
        self.assertEqual(set(events), {None})

    def test_slip_after_a_grasp_is_no_miss(self):
        _, events = self.run_hand([.05] * 3 + [0.] * 20, [0.] * 3 + [0.] * 10 + [2.] * 10)
        self.assertEqual(set(events), {None})

    def test_miss_kept_when_open_then_grasp(self):
        hand, events = self.run_hand([.05] * 2 + [0.] * 10 + [.05] * 60 + [0.] * 10, [0.] * 2 + [1.4] * 10 + [0.] * 60 + [.1] * 10)
        self.assertEqual([(t, e) for t, e in enumerate(events) if e], [(7, 'miss'), (77, 'grasp')])
        self.assertFalse(hand.active)

    def test_second_miss_restarts(self):
        hand, events = self.run_hand([.05] * 2 + [0.] * 10 + [.05] * 10 + [0.] * 10, [0.] * 2 + [1.4] * 10 + [0.] * 10 + [1.4] * 10)
        self.assertEqual([(t, e) for t, e in enumerate(events) if e], [(7, 'miss'), (27, 'miss')])
        self.assertEqual((hand.active, hand.since, hand.misses, hand.reopened), (True, 27, 2, False))


class Arms(unittest.TestCase):
    def test_current_is_the_live_program(self):
        a = rollout(policy(live.ChunkPolicy))[0]
        b, _, logs = rollout(policy(program.RereachPolicy, 'current'))
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(any(l['right']['active'] for l in logs))       # detected and logged, not acted on
        self.assertTrue(np.array_equal(a, rollout(policy(program.RereachPolicy))[0]))

    def test_latest(self):
        a = rollout(policy(live.ChunkPolicy))[0]
        b, newest, logs = rollout(policy(program.RereachPolicy, 'latest', blend=5))
        on = np.array([l['right']['active'] for l in logs])
        start, end = np.flatnonzero(on)[[0, -1]]
        self.assertEqual((start, end), (45, 84))
        rest = np.setdiff1d(np.arange(216), np.r_[RIGHT])
        self.assertTrue(np.array_equal(a[:, rest], b[:, rest]))         # grippers and the other arm are those of A
        self.assertTrue(np.array_equal(a[:start], b[:start]))
        self.assertTrue(np.array_equal(b[start + 4:end + 1, RIGHT], newest[start + 4:end + 1, RIGHT]))     # also while open
        self.assertTrue(np.array_equal(a[end + 5:], b[end + 5:]))       # normal control again after the blend

    def test_second_empty_close_stays_on(self):
        _, _, logs = rollout(policy(program.RereachPolicy, 'latest'), second_contact=0.)
        self.assertTrue(logs[-1]['right']['active'])
        self.assertEqual(logs[-1]['right']['misses'], 2)

    def test_jepa_candidates_and_cap(self):
        scorer = Scorer(0., reject=[50])
        p = policy(program.RereachPolicy, 'jepa', scorer, blend=1, rho=.3)
        _, _, logs = rollout(p, 61)
        row = logs[60]['right']
        self.assertEqual(min(scorer.asked), 45)         # nothing from before the miss
        self.assertNotIn(50, scorer.asked)              # rejected once = gone
        self.assertAlmostEqual(row['weights'][-1], .7)
        self.assertAlmostEqual(sum(row['weights']), 1)

    def test_jepa_without_usable_errors_is_latest(self):
        a = rollout(policy(program.RereachPolicy, 'latest'))[0]
        b = rollout(policy(program.RereachPolicy, 'jepa', Scorer(np.nan)))[0]
        self.assertTrue(np.array_equal(a, b))

    def test_second_miss_drops_candidates(self):
        scorer = Scorer()
        rollout(policy(program.RereachPolicy, 'jepa', scorer), 90, second_contact=0.)
        self.assertGreaterEqual(min(scorer.asked), 85)

    def test_command_formula(self):
        chunks = [(s, np.full((50, 18), float(s))) for s in range(10, 13)]
        arms = RereachArms('jepa', contact_model(), Scorer(0.), blend=1, rho=.4)
        arms.hands['right'].active, arms.hands['right'].since = True, 10
        state = np.zeros(216); state[[7, 16]] = .05
        out, _ = arms.step(12, state, chunks, np.zeros(216))
        np.testing.assert_allclose(out[RIGHT], .6 * 12 + .2 * 10 + .2 * 11)
        np.testing.assert_array_equal(out[LEFT], 0)

    def test_step_cap(self):
        a = rollout(policy(live.ChunkPolicy))[0]
        b, _, logs = rollout(policy(program.RereachPolicy, 'latest', blend=2, step_cap=.004), 200)
        start = np.flatnonzero([l['right']['active'] for l in logs])[0]
        self.assertTrue(np.array_equal(a[:start], b[:start]))
        moved = np.abs(np.diff(b[start - 1:90, RIGHT], axis=0)).max()
        self.assertLessEqual(moved, .004 + 1e-12)
        self.assertTrue(np.array_equal(rollout(policy(live.ChunkPolicy), 200)[0][-1], b[-1]))     # A again once caught up

    def test_reset_and_end_of_trial(self):
        p = policy(program.RereachPolicy, 'latest')
        rollout(p, 60)
        self.assertTrue(p.rereach.hands['right'].active)
        p.reset()
        self.assertFalse(p.rereach.hands['right'].active)
        self.assertIn('right', p.rereach.baseline)
        p.end_trial()
        self.assertEqual((p.rereach.baseline, p.rereach.ramp['right']), ({}, 0))


class Arguments(unittest.TestCase):
    BASE = ['--ckpt_path', 'x.ckpt', '--temporal-agg', '--binary-gripper', '--gripper-agg-weight', '1', '--rereach-contact', __file__]

    def test_default_is_current(self):
        self.assertEqual(program.parse_args(self.BASE).rereach_arm, 'current')

    def test_refused(self):
        for bad in (['--rereach-rho', '.5'], ['--temporal-agg-steps', '2'], ['--right-miss-reopen'], ['--rereach-blend', '0'],
                    ['--rereach-arm', 'latest', '--execute'], ['--rereach-step-cap-deg', '0'],
                    ['--rereach-arm', 'jepa', '--rereach-jepa', 'missing.pt']):
            with self.assertRaises(SystemExit):
                program.parse_args(self.BASE + bad)


if __name__ == '__main__':
    unittest.main()
