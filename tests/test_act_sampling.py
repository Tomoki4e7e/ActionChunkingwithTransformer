import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from policy import ACTPolicy


class ACTSamplingTest(TestCase):
    def test_latent_injection_with_identical_tactile_snapshots(self):
        torch.manual_seed(5)
        cfg = dict(state_dim=216, separate_tactile_token=True, device='cpu', pretrained_backbone=False,
                   hidden_dim=16, dim_feedforward=32, camera_names=['camera_right'], enc_layers=1,
                   dec_layers=1, nheads=4, num_queries=3, kl_weight=1)
        policy = ACTPolicy(cfg, model_argv=[]).eval()
        state = torch.randn(1, 216)
        image = torch.rand(1, 1, 3, 32, 32)
        original = state.clone(), image.clone()
        with torch.inference_mode():
            nominal = policy(state, image)
        torch.testing.assert_close(policy.predict_chunk(state, image, torch.zeros(1, 32)), nominal)
        with self.assertRaises(ValueError):
            policy.predict_chunk(state, image, torch.zeros(1, 31))

        batches = []
        def snapshot(module, args, kwargs):
            q, im, _ = args
            batches.append(len(q))
            torch.testing.assert_close(q, state.expand_as(q))
            torch.testing.assert_close(im, policy.image_input(image).expand_as(im))
        hook = policy.model.register_forward_pre_hook(snapshot, with_kwargs=True)
        torch.manual_seed(21)
        samples = policy.sample_action_chunks(state, image, 5, 2)
        hook.remove()
        self.assertEqual(batches, [2, 2, 1])
        self.assertEqual(samples.shape, (5, 3, 216))
        self.assertGreater(samples.std(0).mean().item(), 0)
        torch.manual_seed(21)
        latent = torch.randn(5, policy.model.latent_dim)
        expected = torch.cat([policy.predict_chunk(state, image, z[None]) for z in latent])
        torch.testing.assert_close(samples, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state, original[0])
        torch.testing.assert_close(image, original[1])
        policy.train()
        with self.assertRaises(ValueError):
            policy.sample_action_chunks(state, image, 5)

    @torch.no_grad()
    def test_recorded_checkpoint_against_pre_aac_outputs(self):
        root = Path(__file__).resolve().parents[1]
        folder = root / 'log/sock_v4/rgb_tactile_token/20261209_1830_13'
        checkpoint = folder / 'policy_best.ckpt'
        if not checkpoint.exists():
            self.skipTest('Local v4 RGB reference checkpoint is unavailable')
        config = yaml.safe_load((folder / 'config.yaml').read_text())
        data = root / config['dataset_dir'] / 'eval'
        if not (data / 'camera_right.npy').exists():
            self.skipTest('Local v4 evaluation recording is unavailable')
        state = np.load(data / 'robot_states.npy', mmap_mode='r')[0]
        pixels = np.load(data / 'camera_right.npy', mmap_mode='r')[0, 0]
        image = torch.tensor(pixels).permute(2, 0, 1)[None, None].float() / 255
        with np.load(folder / 'dataset_stats.npz') as stats:
            q = torch.tensor((state[0] - stats['qpos_mean']) / stats['qpos_std']).float()[None]
            a = torch.tensor((state[1:51] - stats['action_mean']) / stats['action_std']).float()[None]
        policy = ACTPolicy(dict(config, device='cpu', pretrained_backbone=False), model_argv=[])
        policy.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
        policy.eval()
        # Pre-AAC revision, eval episode 0, across arm, finger, torque and tactile outputs.
        legacy = torch.tensor([[-1.6244, 1.1868, -.4067, .8287, .7026, 1.8611, -.0456],
                               [-1.5583, 1.1871, -.5228, .8392, .6843, 1.8943, -.0412],
                               [-.9827, 1.1795, -.9039, .8528, .5515, 1.9399, -.0586]])
        prediction = policy(q, image)
        torch.testing.assert_close(prediction[0, [0, 13, 49]][:, [0, 7, 9, 16, 23, 40, 215]], legacy,
                                   rtol=0, atol=6e-5)
        torch.testing.assert_close(policy.predict_chunk(q, image), prediction)
        policy.train()
        torch.manual_seed(123)
        losses = policy(q, image, a, torch.zeros(1, 50, dtype=torch.bool))
        for key, value in dict(l1=.0950147733, kl=.0022253692, loss=.1172684655).items():
            torch.testing.assert_close(losses[key], torch.tensor(value), rtol=1e-4, atol=1e-5)
