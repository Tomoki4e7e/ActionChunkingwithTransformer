from pathlib import Path
import sys
from unittest import TestCase

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from imitate_episodes import make_policy


class ACTTactileTokenTest(TestCase):
    def test_tactile_input_reaches_both_encoders(self):
        for state_dim, proprio_dim in ((36, 28), (216, 36)):
            with self.subTest(state_dim=state_dim):
                config = dict(state_dim=state_dim, separate_tactile_token=True, device='cpu',
                              pretrained_backbone=False, hidden_dim=16, dim_feedforward=32,
                              camera_names=['camera_right'], enc_layers=1, dec_layers=1,
                              nheads=4, num_queries=3, kl_weight=1)
                policy = make_policy('ACT', config).eval()
                state = torch.randn(2, state_dim)
                images = torch.rand(2, 1, 3, 32, 32)
                actions = torch.randn(2, 3, state_dim)
                padding = torch.tensor([[False, True, True], [False, False, True]])
                loss = policy(state, images, actions, padding)['loss']
                loss.backward()

                model = policy.model
                self.assertEqual(model.input_proj_robot_state.in_features, proprio_dim)
                self.assertEqual(model.encoder_joint_proj.in_features, proprio_dim)
                for layer in (model.encoder_tactile_proj, model.input_proj_tactile):
                    self.assertEqual(layer.in_features, state_dim - proprio_dim)
                    self.assertTrue(torch.isfinite(layer.weight.grad).all())
                    self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
                with torch.inference_mode():
                    prediction = policy(state, images)
                    state[:, proprio_dim:] += 1
                    self.assertEqual(prediction.shape, actions.shape)
                    self.assertFalse(torch.allclose(prediction, policy(state, images)))
