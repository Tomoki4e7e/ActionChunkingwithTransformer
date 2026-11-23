from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.utils import EpisodicDataset, get_norm_stats


class EpisodeLengthTest(unittest.TestCase):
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
