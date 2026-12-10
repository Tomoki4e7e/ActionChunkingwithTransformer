from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.utils import EpisodicDataset, augment_background_luma, get_norm_stats


class EpisodeLengthTest(unittest.TestCase):
    def test_only_train_luminance_in_packed_background_is_augmented(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.full((1, 2, 4, 9, 3), 170, dtype=np.uint8)
            eligible = np.zeros(pixels.shape[:-1], dtype=bool)
            eligible[..., 8] = True  # The last pixel is in a partially filled byte.
            for mode in ('train', 'test'):
                split = root / mode
                split.mkdir()
                np.save(split / 'robot_states.npy', np.ones((1, 2, 1)))
                np.save(split / 'camera.npy', pixels)
                np.save(split / 'camera_background.packbits.npy', np.packbits(eligible, axis=-1))
            stats = get_norm_stats(root)
            plain = torch.from_numpy(pixels[0, 0]).permute(2, 0, 1).float() / 255
            for strong in (False, True):
                for mode in ('train', 'test'):
                    ds = EpisodicDataset(root, ['camera'], stats, mode, strong_background_aug=strong)
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(0)  # First draw is below both application probabilities.
                        sample = ds[0][0][0]
                    changes = sample != plain
                    self.assertFalse(changes[:2].any())
                    self.assertFalse(changes[2, :, :8].any())
                    self.assertEqual(bool(changes[2, :, 8].any()), mode == 'train')

    def test_strong_background_more_frequent_and_larger_changes(self):
        packed = np.packbits(np.ones((32, 48), dtype=bool), axis=-1)
        with torch.random.fork_rng(devices=[]):
            for seed in (0, 1):  # First draws 0.496 and 0.758.
                errors = []
                for strong in (False, True):
                    torch.manual_seed(seed)
                    image = torch.zeros(3, 32, 48)
                    augment_background_luma(image, packed, strong=strong)
                    errors.append(image[2].mean().item())
                self.assertGreater(errors[1], errors[0])
                self.assertEqual(errors[0] == 0, seed == 1)

    def test_real_frames_only_in_stats_and_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, test = root / 'train', root / 'test'
            train.mkdir()
            test.mkdir()
            # Trailing data must never become an observation, target, or statistic.
            states = np.array([[1, 2, 99, 99], [3, 4, 5, 6]], dtype=np.float64)[:, :, None]
            np.save(train / 'robot_states.npy', states)
            np.save(train / 'episode_end.npy', [2, 6])
            np.save(train / 'camera.npy', np.zeros((2, 4, 1, 1, 3), dtype=np.uint8))
            # Fixed-length validation data without metadata, with a different width.
            np.save(test / 'robot_states.npy', np.array([[[7.], [8.], [9.]]]))
            stats = get_norm_stats(root)
            np.testing.assert_allclose(stats['qpos_mean'], [5.])
            np.testing.assert_allclose(stats['action_std'], [np.arange(1, 10).std(ddof=1)])
            ds = EpisodicDataset(root, ['camera'], stats, 'train', action_horizon=5)
            for episode, length in enumerate((2, 4)):
                with patch('numpy.random.randint', return_value=length - 2) as sample:
                    _, obs, actions, mask = ds[episode]
                sample.assert_called_once_with(length - 1)
                np.testing.assert_array_equal(mask, [False, True, True, True, True])
                restored = actions.numpy()[0] * stats['action_std'] + stats['action_mean']
                np.testing.assert_allclose(restored, states[episode, length - 1], atol=1e-6)
                restored = obs.numpy() * stats['qpos_std'] + stats['qpos_mean']
                np.testing.assert_allclose(restored, states[episode, length - 2], atol=1e-6)
