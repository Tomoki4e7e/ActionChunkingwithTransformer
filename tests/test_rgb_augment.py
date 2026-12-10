from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.rgb_augment import RGBAugmentConfig, augment_rgb, random_affine
from src.utils import EpisodicDataset, get_norm_stats

NO_PHOTO = dict(brightness=0, contrast=0, saturation=0, hue=0, gamma=(1, 1), channel_gain=0,
                p_blur=0, p_noise=0, p_jpeg=0)


class RGBAugmentTest(unittest.TestCase):
    def test_identity_geometry_is_exact(self):
        image = torch.rand(3, 24, 32)
        cfg = RGBAugmentConfig(shift_x=0, shift_up=0, shift_down=0, rotate_deg=0, scale=(1, 1))
        torch.testing.assert_close(random_affine(image, cfg), image, atol=1e-5, rtol=0)

    def test_shift_moves_content_down_by_whole_pixels(self):
        image = torch.zeros(3, 24, 32)
        image[:, 5, 10] = 1
        cfg = RGBAugmentConfig(shift_x=0, shift_up=-3, shift_down=3, rotate_deg=0, scale=(1, 1))
        out = random_affine(image, cfg)  # ty is fixed to +3: content moves 3 px down.
        self.assertEqual(tuple(torch.nonzero(out[0] > 0.5)[0].tolist()), (8, 10))

    def test_output_is_valid_and_p_zero_is_passthrough(self):
        torch.manual_seed(0)
        image = torch.rand(3, 240, 320)
        for _ in range(20):
            out = augment_rgb(image)
            self.assertEqual(out.shape, image.shape)
            self.assertTrue(torch.isfinite(out).all() and out.min() >= 0 and out.max() <= 1)
        self.assertIs(augment_rgb(image, RGBAugmentConfig(p=0)), image)

    def test_top_rows_stay_in_view(self):
        # The top row must still come from near the original top edge after any allowed geometry.
        torch.manual_seed(0)
        rows = torch.arange(240, dtype=torch.float32)[:, None].expand(240, 320) / 239
        image = rows.expand(3, 240, 320).clone()
        cfg = RGBAugmentConfig(p=1, **NO_PHOTO)
        worst = max(float(augment_rgb(image, cfg)[0, 0].max()) * 239 for _ in range(200))
        self.assertLess(worst, 25)

    def test_dataset_augments_train_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.random.default_rng(0).integers(0, 256, (1, 3, 24, 32, 3), dtype=np.uint8)
            for mode in ('train', 'test'):
                (root / mode).mkdir()
                np.save(root / mode / 'robot_states.npy', np.ones((1, 3, 1)))
                np.save(root / mode / 'camera.npy', pixels)
            stats = get_norm_stats(root)
            cfg = RGBAugmentConfig(p=1)
            train = EpisodicDataset(root, ['camera'], stats, 'train', rgb_aug=cfg)
            test = EpisodicDataset(root, ['camera'], stats, 'test', rgb_aug=cfg)
            plain = torch.from_numpy(pixels[0]).permute(0, 3, 1, 2).float() / 255
            image = test[0][0][0]
            self.assertTrue(any(torch.equal(image, frame) for frame in plain))
            image = train[0][0][0]
            self.assertFalse(any(torch.equal(image, frame) for frame in plain))


if __name__ == '__main__':
    unittest.main()


class ShadowAndPhaseTest(unittest.TestCase):
    def test_shadow_only_darkens_within_bounds(self):
        from src.rgb_augment import random_shadow
        torch.manual_seed(0)
        image = torch.rand(3, 240, 320) * 0.8 + 0.2
        cfg = RGBAugmentConfig(p_shadow=1)
        for _ in range(10):
            out = random_shadow(image, cfg)
            ratio = out / image
            self.assertTrue((ratio <= 1 + 1e-6).all())
            self.assertGreaterEqual(float(ratio.min()), cfg.shadow_darkness[0] - 1e-6)
            self.assertLess(float(ratio.min()), 0.95)  # Something is actually shaded.

    def test_rgb_aug_default_has_no_shadow(self):
        self.assertEqual(RGBAugmentConfig().p_shadow, 0.0)

    def test_phase_labels_follow_gripper_opening(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
        from attention_eval import phases
        states = np.zeros((40, 216))
        states[:, [7, 16]] = 0.05
        states[15:30, 7] = 0.01  # Left gripper closed from frame 15 to 29.
        labels = phases(states)
        self.assertEqual(labels[0], 'reach')
        self.assertEqual(set(labels[12:19]), {'grasp'})
        self.assertEqual(labels[22], 'manipulate')
        self.assertEqual(labels[35], 'release')
