from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from imitate_episodes import make_policy
from rgb_augment import RGBAugmentConfig, augment_rgb
from utils import EpisodicDataset, get_norm_stats


def tiny_policy(weight=1.0, goal=0.5):
    config = dict(state_dim=36, separate_tactile_token=True, device='cpu', pretrained_backbone=False,
                  hidden_dim=16, dim_feedforward=32, camera_names=['camera_right'], enc_layers=1,
                  dec_layers=1, nheads=4, num_queries=3, kl_weight=1, attn_guide_weight=weight,
                  attn_guide_goal=goal, attn_guide_min_cover=0.1)
    return make_policy('ACT', config)


class AugmentWithMaskTest(unittest.TestCase):
    def test_mask_follows_the_image_warp(self):
        image = torch.zeros(3, 240, 320)
        image[:, 100:140, 200:260] = 1
        mask = image[:1].clone()
        cfg = RGBAugmentConfig(p=1, brightness=0, contrast=0, saturation=0, hue=0, gamma=(1, 1),
                               channel_gain=0, p_blur=0, p_noise=0, p_jpeg=0)
        for seed in range(5):
            torch.manual_seed(seed)
            out, warped = augment_rgb(image, cfg, mask)
            self.assertTrue(torch.allclose(out[0], warped[0], atol=1e-5))

    def test_untouched_without_augmentation(self):
        image, mask = torch.rand(3, 24, 32), torch.rand(1, 24, 32)
        out, same = augment_rgb(image, RGBAugmentConfig(p=0), mask)
        self.assertIs(same, mask)


class AttentionGuidanceLossTest(unittest.TestCase):
    def setUp(self):
        self.policy = tiny_policy().train()
        self.target = torch.zeros(2, 1, 8, 12)  # 1/8 resolution -> 2 x 3 token grid
        self.target[:, :, :4, :4] = 1            # covers token (0, 0) only

    def attention(self, image_weights):
        prefix = torch.full((2, 3, 3), 0.01)
        image = image_weights.expand(2, 3, 6) * (1 - 0.03)
        return torch.cat([prefix, image], dim=-1).requires_grad_()

    def test_focused_attention_costs_nothing_uniform_attention_costs(self):
        focused = torch.tensor([1.0, 0, 0, 0, 0, 0])
        self.policy._decoder_attn = self.attention(focused)
        loss, share, area = self.policy.attention_guidance(self.target)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)
        self.assertAlmostEqual(share.item(), 1.0, places=5)
        self.assertAlmostEqual(area.item(), 1 / 6, places=5)
        uniform = torch.full((6,), 1 / 6)
        attn = self.attention(uniform)
        self.policy._decoder_attn = attn
        loss, share, _ = self.policy.attention_guidance(self.target)
        self.assertAlmostEqual(share.item(), 1 / 6, places=5)
        self.assertAlmostEqual(loss.item(), float(np.log(0.5) - np.log(1 / 6)), places=4)
        loss.backward()
        self.assertTrue((attn.grad[..., 3] < 0).all())  # more attention on the target token lowers the loss

    def test_samples_without_target_are_ignored(self):
        self.policy._decoder_attn = self.attention(torch.full((6,), 1 / 6))
        loss, _, _ = self.policy.attention_guidance(torch.zeros(2, 1, 8, 12))
        self.assertEqual(loss.item(), 0.0)

    def test_end_to_end_gradient_reaches_backbone(self):
        torch.manual_seed(0)
        state, images = torch.randn(2, 36), torch.rand(2, 1, 3, 64, 96)
        actions, padding = torch.randn(2, 3, 36), torch.zeros(2, 3, dtype=torch.bool)
        target = torch.zeros(2, 1, 8, 12)
        target[:, :, :4, :4] = 1
        out = self.policy(state, images, actions, padding, attn_target=target)
        self.assertIn('attn_guide', out)
        self.assertGreater(out['attn_guide'].item(), 0)
        self.policy.zero_grad()
        out['attn_guide'].backward()
        grads = [p.grad for n, p in self.policy.named_parameters() if 'backbone' in n and p.grad is not None]
        self.assertTrue(grads and any(g.abs().sum() > 0 for g in grads))
        plain = self.policy(state, images, actions, padding)
        self.assertNotIn('attn_guide', plain)
        with torch.inference_mode():
            self.policy.eval()
            self.assertEqual(self.policy(state, images).shape, actions.shape)
            self.assertIsNone(self.policy._decoder_attn)

    def test_off_by_default(self):
        policy = tiny_policy(weight=0.0).train()
        state, images = torch.randn(2, 36), torch.rand(2, 1, 3, 64, 96)
        out = policy(state, images, torch.randn(2, 3, 36), torch.zeros(2, 3, dtype=torch.bool),
                     attn_target=torch.ones(2, 1, 8, 12))
        self.assertNotIn('attn_guide', out)


class DatasetTargetTest(unittest.TestCase):
    def test_train_returns_target_test_does_not(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.full((1, 3, 64, 96, 3), 60, dtype=np.uint8)
            garment = np.zeros((64, 96), bool); garment[10:30, 30:50] = True
            body = np.zeros((64, 96), bool); body[30:50, 32:48] = True
            gripper = np.zeros((64, 96), bool); gripper[12:18, 5:12] = True
            for mode in ('train', 'test'):
                (root / mode).mkdir()
                np.save(root / mode / 'robot_states.npy', np.ones((1, 3, 1)))
                np.save(root / mode / 'camera.npy', pixels)
            stats = get_norm_stats(root)
            with self.assertRaises(ValueError):
                EpisodicDataset(root, ['camera'], stats, 'train', attention_target=True)
            for name, mask in (('sock', garment), ('foot', body), ('gripper', gripper)):
                packed = np.packbits(mask, axis=-1)
                np.save(root / 'train' / f'camera_{name}.packbits.npy', np.broadcast_to(packed, (1, 3, *packed.shape)))
            sample = EpisodicDataset(root, ['camera'], stats, 'train', attention_target=True)[0]
            self.assertEqual(len(sample), 5)
            target = sample[4]['attn_target']
            self.assertEqual(tuple(target.shape), (1, 8, 12))
            self.assertGreater(target[0, 1, 1].item(), 0.5)   # gripper
            self.assertEqual(target[0, 7, 11].item(), 0.0)    # far corner
            sample = EpisodicDataset(root, ['camera'], stats, 'test', attention_target=True)[0]
            self.assertEqual(len(sample), 4)


if __name__ == '__main__':
    unittest.main()
