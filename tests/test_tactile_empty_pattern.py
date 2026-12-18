from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tactile_augment import TactileAugmentConfig, augment_tactile
from tactile_empty_pattern import LEFT, RIGHT, EmptyPattern, checkpoint_pattern, shared_direction


def pattern(folder, seed=0, c=None):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=90)
    u /= np.linalg.norm(u)
    base = 34000 + rng.normal(0, 30, 90)
    path = Path(folder) / 'p.npz'
    np.savez(path, right_u=u, right_c=base @ u if c is None else c, meta='{}')
    return EmptyPattern(path), u, base


class EmptyPatternTest(unittest.TestCase):
    def test_empty_close_becomes_baseline_and_grasp_keeps_its_other_part(self):
        with tempfile.TemporaryDirectory() as folder:
            p, u, base = pattern(folder)
            rng = np.random.default_rng(1)
            other = rng.normal(size=90)
            other -= (other @ u) * u
            states = np.tile(rng.normal(size=216), (3, 1)).astype(np.float32)
            states[:, RIGHT] = base
            states[1, RIGHT] += 8000 * u                     # finger on finger
            states[2, RIGHT] += 8000 * u + 3000 * other      # sock grasp: pattern part plus its own
            out = p.apply(states)
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_allclose(out[:, :36], states[:, :36])
            np.testing.assert_allclose(out[:, 126:], states[:, 126:])
            np.testing.assert_allclose(out[0, RIGHT], base, atol=0.05)
            np.testing.assert_allclose(out[1, RIGHT], base, atol=0.05)
            np.testing.assert_allclose(out[2, RIGHT] - base, 3000 * other, atol=0.05)
            np.testing.assert_allclose(p.apply(states[None])[0], out)   # any leading shape

    def test_both_sides_are_transformed_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            rng = np.random.default_rng(4)
            u = {s: v / np.linalg.norm(v) for s, v in (('right', rng.normal(size=90)), ('left', rng.normal(size=90)))}
            base = 34000 + rng.normal(0, 30, 216)
            path = Path(folder) / 'both.npz'
            np.savez(path, right_u=u['right'], right_c=base[RIGHT] @ u['right'],
                     left_u=u['left'], left_c=base[LEFT] @ u['left'])
            state = base.copy()
            state[RIGHT] += 8000 * u['right']
            state[LEFT] += 4200 * u['left']
            out = EmptyPattern(path).apply(state)
            np.testing.assert_allclose(out, base, atol=1e-6)
            np.testing.assert_allclose(EmptyPattern(path).apply(out), out, atol=1e-6)    # idempotent

    def test_shared_direction_prefers_many_runs_over_many_frames(self):
        rng = np.random.default_rng(5)
        pattern, other = np.eye(90)[0], np.eye(90)[1]
        vectors, runs = [], []
        for r in range(6):      # 15 pattern frames in each of 6 runs; one run also holds 500 frames of another contact
            vectors.append(4000 * pattern + rng.normal(0, 30, (15, 90)))
            runs += [r] * 15
        vectors.append(9000 * other + rng.normal(0, 30, (500, 90)))
        runs += [0] * 500
        u, members = shared_direction(np.concatenate(vectors), np.array(runs))
        self.assertGreater(u @ pattern, .999)
        self.assertEqual(len(members), 6)

    def test_checkpoint_pattern_only_when_configured(self):
        with tempfile.TemporaryDirectory() as folder:
            pattern(folder)
            (Path(folder) / 'p.npz').rename(Path(folder) / 'tactile_empty_pattern.npz')
            self.assertIsNone(checkpoint_pattern(folder, {}))
            self.assertIsInstance(checkpoint_pattern(folder, {'tactile_empty_pattern': 'x'}), EmptyPattern)

    def test_rejects_non_unit_direction(self):
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / 'bad.npz', right_u=np.ones(90), right_c=0.)
            with self.assertRaises(ValueError):
                EmptyPattern(Path(folder) / 'bad.npz')


class RightSideAugmentTest(unittest.TestCase):
    def rows(self):
        rng = np.random.default_rng(3)
        rows = np.tile(34000 + rng.normal(0, 30, 216), (6, 1))
        rows[:, 36:] += rng.normal(0, 2000, (6, 180))
        return rows, rows[0].copy(), np.full(216, 20.)

    def test_same_right_config_draws_like_no_right_config(self):
        rows, base, sd = self.rows()
        config = TactileAugmentConfig(p=1)
        a = augment_tactile(rows, base, sd, config, np.random.RandomState(5))
        b = augment_tactile(rows, base, sd, replace(config, right=TactileAugmentConfig()), np.random.RandomState(5))
        np.testing.assert_array_equal(a, b)

    def test_offset_only_right_keeps_right_contact_and_changes_left(self):
        rows, base, sd = self.rows()
        right = TactileAugmentConfig(gain=(1, 1), taxel_sd=0, offset_scale=1.5)
        out = augment_tactile(rows, base, sd, TactileAugmentConfig(p=1, right=right), np.random.RandomState(7))
        shift = out[:, 36:126] - rows[:, 36:126]
        np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=0.05)   # one constant offset
        self.assertGreater(np.abs(shift[0]).max(), 1)
        left = (out[1:, 126:] - base[126:]) / (rows[1:, 126:] - base[126:])   # row 0 is the baseline
        self.assertGreater(np.std(left), 0.05)                                                   # gain + footprint


if __name__ == '__main__':
    unittest.main()
