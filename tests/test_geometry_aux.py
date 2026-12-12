from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from geometry_target import GEOM_DIM, GEOM_NAMES, geometry_target, gripper_centroids
from imitate_episodes import make_policy
from rgb_augment import RGBAugmentConfig, augment_rgb
from utils import EpisodicDataset, get_norm_stats

H, W = 240, 320


def scene(sock_top=60, shift=(0, 0)):
    """Foot above the sock (the foot enters at the sock's top edge), two grippers of two fingers each."""
    dx, dy = shift
    sock = np.zeros((H, W), bool); sock[sock_top + dy:sock_top + 50 + dy, 120 + dx:160 + dx] = True
    foot = np.zeros((H, W), bool); foot[max(0, sock_top - 40 + dy):sock_top + dy, 125 + dx:155 + dx] = True
    grip = np.zeros((H, W), bool)
    for x in (60, 75, 195, 210):  # fingers 6 px wide: left gripper centroid x 70, right x 205
        grip[100 + dy:110 + dy, x + dx:x + 6 + dx] = True
    return sock, foot, grip


def tiny_policy(weight=1.0, source='backbone'):
    config = dict(state_dim=36, separate_tactile_token=True, device='cpu', pretrained_backbone=False,
                  hidden_dim=16, dim_feedforward=32, camera_names=['camera_right'], enc_layers=1,
                  dec_layers=1, nheads=4, num_queries=3, kl_weight=1, lr=1e-4,
                  geom_aux_weight=weight, geom_aux_source=source)
    return make_policy('ACT', config)


class GeometryTargetTest(unittest.TestCase):
    def test_values(self):
        target, valid = geometry_target(*scene(sock_top=60))
        self.assertTrue(valid.all())
        t = dict(zip(GEOM_NAMES, target.tolist()))
        self.assertAlmostEqual(t['sock_x'], 139.5 / 32, places=3)
        self.assertAlmostEqual(t['sock_y'], 84.5 / 24, places=3)
        self.assertAlmostEqual(t['open_y'], 60 / 24, delta=0.15)    # contact zone straddles the top edge
        self.assertAlmostEqual(t['left_dx'], (t['open_x'] * 32 - 70) / 32, places=2)
        self.assertAlmostEqual(t['right_dx'], (t['open_x'] * 32 - 205) / 32, places=2)
        self.assertAlmostEqual(t['left_dy'], (t['open_y'] * 24 - 104.5) / 24, places=2)

    def test_opening_follows_sock_position(self):
        deep, _ = geometry_target(*scene(sock_top=30))
        shallow, _ = geometry_target(*scene(sock_top=70))
        i = GEOM_NAMES.index('left_dy')
        self.assertAlmostEqual((shallow[i] - deep[i]).item() * 24, 40, delta=1)

    def test_relative_offsets_survive_translation(self):
        base, _ = geometry_target(*scene())
        moved, _ = geometry_target(*scene(shift=(10, 12)))
        self.assertTrue(torch.allclose(base[4:], moved[4:], atol=1e-3))         # gripper -> opening
        self.assertAlmostEqual((moved[1] - base[1]).item() * 24, 12, places=3)  # absolute moves

    def test_missing_parts_are_invalid(self):
        sock, foot, grip = scene()
        _, valid = geometry_target(sock, np.zeros_like(foot), grip)
        self.assertEqual(valid.tolist(), [True, True] + [False] * 6)
        _, valid = geometry_target(np.zeros_like(sock), foot, grip)
        self.assertFalse(valid.any())
        one = grip.copy(); one[:, 150:] = False   # only the image-left gripper visible
        _, valid = geometry_target(sock, foot, one)
        self.assertEqual(valid.tolist(), [True] * 6 + [False] * 2)

    def test_fingers_are_grouped_per_gripper(self):
        left, right = gripper_centroids(scene()[2])
        self.assertAlmostEqual(left[0], 70, places=3)
        self.assertAlmostEqual(right[0], 205, places=3)

    def test_warped_masks_follow_the_image(self):
        sock, foot, grip = scene()
        masks = torch.stack([torch.from_numpy(m).float() for m in (sock, foot, grip)])
        cfg = RGBAugmentConfig(p=1, rotate_deg=0, scale=(1, 1), brightness=0, contrast=0, saturation=0,
                               hue=0, gamma=(1, 1), channel_gain=0, p_blur=0, p_noise=0, p_jpeg=0)
        base, _ = geometry_target(sock, foot, grip)
        for seed in range(3):
            torch.manual_seed(seed)
            _, warped = augment_rgb(torch.rand(3, H, W), cfg, masks)
            moved, valid = geometry_target(*(warped > 0.5))
            self.assertTrue(valid.all())
            self.assertTrue(torch.allclose(base[4:], moved[4:], atol=0.05))


class GeometryLossTest(unittest.TestCase):
    def batch(self):
        torch.manual_seed(0)
        state, images = torch.randn(2, 36), torch.rand(2, 1, 3, 64, 96)
        actions, padding = torch.randn(2, 3, 36), torch.zeros(2, 3, dtype=torch.bool)
        target = torch.randn(2, 1, GEOM_DIM)
        valid = torch.ones(2, 1, GEOM_DIM, dtype=torch.bool)
        return state, images, actions, padding, target, valid

    def test_loss_and_gradients(self):
        for source in ('backbone', 'memory'):
            policy = tiny_policy(source=source).train()
            state, images, actions, padding, target, valid = self.batch()
            out = policy(state, images, actions, padding, geom_target=target, geom_valid=valid)
            self.assertIn('geom_aux', out)
            self.assertGreater(out['geom_aux'].item(), 0)
            policy.zero_grad()
            out['geom_aux'].backward()
            for prefix in ('geom_head.', 'model.input_proj.'):
                grads = [p.grad for n, p in policy.named_parameters() if n.startswith(prefix)]
                self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads), (source, prefix))
            if source == 'memory':
                grads = [p.grad for n, p in policy.named_parameters() if 'transformer.encoder' in n]
                self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads))
            # The head is in the optimizer.
            owned = {id(p) for g in policy.optimizer.param_groups for p in g['params']}
            self.assertTrue(all(id(p) in owned for p in policy.geom_head.parameters()))

    def test_invalid_entries_carry_no_loss(self):
        policy = tiny_policy().train()
        state, images, actions, padding, target, valid = self.batch()
        out = policy(state, images, actions, padding, geom_target=target, geom_valid=torch.zeros_like(valid))
        self.assertEqual(out['geom_aux'].item(), 0.0)

    def test_the_head_learns_a_simple_target(self):
        torch.manual_seed(0)
        policy = tiny_policy().train()
        state, images, actions, padding, _, valid = self.batch()
        target = images[:, :, 0, :32, :].mean((-1, -2))[..., None].repeat(1, 1, GEOM_DIM) * 4  # depends on image
        first = None
        for _ in range(150):
            out = policy(state, images, actions, padding, geom_target=target, geom_valid=valid)
            policy.optimizer.zero_grad()
            out['geom_aux'].backward()
            policy.optimizer.step()
            first = first if first is not None else out['geom_aux'].item()
        self.assertLess(out['geom_aux'].item(), 0.5 * first)

    def test_off_and_inference_unchanged(self):
        policy = tiny_policy(weight=0.0).train()
        self.assertFalse(hasattr(policy, 'geom_head'))
        state, images, actions, padding, target, valid = self.batch()
        out = policy(state, images, actions, padding, geom_target=target, geom_valid=valid)
        self.assertNotIn('geom_aux', out)
        policy = tiny_policy().eval()
        with torch.inference_mode():
            self.assertEqual(policy(state, images).shape, actions.shape)
        self.assertEqual(policy._tokens, [])   # nothing kept outside training passes

    def test_state_dict_round_trip_and_old_checkpoints(self):
        policy = tiny_policy()
        again = tiny_policy()
        again.load_state_dict(policy.state_dict())  # strict: the head is saved and restored
        old = tiny_policy(weight=0.0).state_dict()
        missing, unexpected = tiny_policy().load_state_dict(old, strict=False)
        self.assertTrue(missing and all(k.startswith('geom_head.') for k in missing))
        self.assertEqual(unexpected, [])


class DatasetGeometryTest(unittest.TestCase):
    def test_train_returns_geometry_test_does_not(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.full((1, 3, H, W, 3), 60, dtype=np.uint8)
            for mode in ('train', 'test'):
                (root / mode).mkdir()
                np.save(root / mode / 'robot_states.npy', np.ones((1, 3, 1)))
                np.save(root / mode / 'camera.npy', pixels)
            stats = get_norm_stats(root)
            for name, mask in zip(('sock', 'foot', 'gripper'), scene()):
                packed = np.packbits(mask, axis=-1)
                np.save(root / 'train' / f'camera_{name}.packbits.npy', np.broadcast_to(packed, (1, 3, *packed.shape)))
            expected, _ = geometry_target(*scene())
            sample = EpisodicDataset(root, ['camera'], stats, 'train', geometry_target=True)[0]
            self.assertEqual(len(sample), 5)
            self.assertEqual(tuple(sample[4]['geom_target'].shape), (1, GEOM_DIM))
            self.assertTrue(sample[4]['geom_valid'].all())
            self.assertTrue(torch.allclose(sample[4]['geom_target'][0], expected))
            self.assertNotIn('attn_target', sample[4])
            both = EpisodicDataset(root, ['camera'], stats, 'train', geometry_target=True, attention_target=True,
                                   rgb_aug=True)[0]
            self.assertEqual(set(both[4]), {'attn_target', 'geom_target', 'geom_valid'})
            self.assertEqual(len(EpisodicDataset(root, ['camera'], stats, 'test', geometry_target=True)[0]), 4)


if __name__ == '__main__':
    unittest.main()
