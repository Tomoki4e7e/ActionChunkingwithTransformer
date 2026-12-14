from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tactile_augment import GRIPPERS, TactileAugmentConfig, augment_tactile, episode_baselines, parse_tactile_aug


def contact_rows(t=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.zeros((t, 216), np.float32)
    rows[:, :36] = rng.normal(size=(t, 36))
    base = np.full(216, 34000.0, np.float32)
    rows[:, 36:] = base[36:] + rng.normal(0, 500, size=(t, 180))
    return rows, base


class TactileAugmentTest(unittest.TestCase):
    def test_off_is_identity_and_arms_never_change(self):
        rows, base = contact_rows()
        same = augment_tactile(rows, base, None, TactileAugmentConfig(p=0.0))
        np.testing.assert_array_equal(same, rows)
        out = augment_tactile(rows, base, np.full(216, 30, np.float32), TactileAugmentConfig(p=1.0),
                              np.random.RandomState(1))
        np.testing.assert_array_equal(out[:, :36], rows[:, :36])
        self.assertFalse(np.allclose(out[:, 36:], rows[:, 36:]))

    def test_gain_only_scales_the_contact_about_the_baseline(self):
        rows, base = contact_rows()
        config = TactileAugmentConfig(p=1.0, gain=(0.5, 0.5), taxel_sd=0.0, offset_scale=0.0)
        out = augment_tactile(rows, base, None, config)
        np.testing.assert_allclose(out[:, 36:] - base[36:], 0.5 * (rows[:, 36:] - base[36:]), atol=0.01)

    def test_footprint_keeps_the_contact_norm_and_one_draw_covers_the_chunk(self):
        rows, base = contact_rows(t=20)
        config = TactileAugmentConfig(p=1.0, gain=(1.0, 1.0), taxel_sd=1.0, offset_scale=0.0)
        out = augment_tactile(rows, base, None, config, np.random.RandomState(3))
        for sl in GRIPPERS:
            before = np.square(rows[:, sl] - base[sl]).sum()
            after = np.square(out[:, sl] - base[sl]).sum()
            self.assertAlmostEqual(after / before, 1.0, places=3)
            # Same per-taxel factor at every step (and on x, y, z): fit it, the residual is only float32 rounding.
            a = (rows[:, sl] - base[sl]).reshape(20, 30, 3).astype(np.float64)
            b = (out[:, sl] - base[sl]).reshape(20, 30, 3).astype(np.float64)
            factor = (a * b).sum((0, 2)) / (a * a).sum((0, 2))
            np.testing.assert_allclose(b, a * factor[None, :, None], atol=0.02)

    def test_parse_and_baselines(self):
        self.assertEqual(parse_tactile_aug('default'), TactileAugmentConfig())
        c = parse_tactile_aug('p=0.5,gain=0.2:2,taxel_sd=0.7,offset_scale=0')
        self.assertEqual((c.p, c.gain, c.taxel_sd, c.offset_scale), (0.5, (0.2, 2.0), 0.7, 0.0))
        for bad in ('gain=2:1', 'p=1.5', 'foo=1', 'gain=0.3'):
            with self.assertRaises(ValueError):
                parse_tactile_aug(bad)
        states = np.zeros((2, 10, 216), np.float32)
        states[0, :5] = 1.0
        states[0, 5:] = 9.0
        states[1, :3] = 4.0
        states[1, 3:] = 100.0
        b = episode_baselines(states, np.array([10, 3]))
        np.testing.assert_allclose(b[:, 0], [1.0, 4.0])

    def test_dataset_applies_the_same_draw_to_observation_and_actions(self):
        from utils import EpisodicDataset
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp) / 'train'
            split.mkdir()
            rows, base = contact_rows(t=12)
            states = np.stack([rows, rows])
            np.save(split / 'robot_states.npy', states)
            np.save(split / 'episode_end.npy', np.array([12, 24]))
            np.save(split / 'camera_right.npy', np.zeros((2, 12, 8, 8, 3), np.uint8))
            stats = {'qpos_mean': np.zeros(216, np.float32), 'qpos_std': np.ones(216, np.float32),
                     'action_mean': np.zeros(216, np.float32), 'action_std': np.ones(216, np.float32)}
            ds = EpisodicDataset(tmp, ['camera_right'], stats, 'train', action_horizon=4,
                                 tactile_aug=TactileAugmentConfig(p=1.0, gain=(0.5, 0.5), taxel_sd=0.0, offset_scale=0.0))
            np.random.seed(0)
            _, qpos, actions, is_pad = ds[0]
            b = ds.tactile_baselines[0]
            np.testing.assert_allclose(qpos[:36].numpy(), states[0, :, :36][np.isclose(states[0, :, 0], qpos[0].item())][0])
            valid = actions[~is_pad].numpy()
            # Every tactile channel is baseline + 0.5 x contact of some real frame.
            for r in np.concatenate([qpos.numpy()[None], valid]):
                k = int(np.argmin(np.abs(states[0, :, :36] - r[:36]).sum(1)))
                np.testing.assert_allclose(r[36:], b[36:] + 0.5 * (states[0, k, 36:] - b[36:]), rtol=1e-4, atol=1e-2)


if __name__ == '__main__':
    unittest.main()
