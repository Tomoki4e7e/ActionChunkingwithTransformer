from pathlib import Path
import sys
from unittest import TestCase

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from imitate_episodes import make_policy


def policy(**extra):
    torch.manual_seed(0)
    return make_policy('ACT', dict(state_dim=216, separate_tactile_token=True, device='cpu', pretrained_backbone=False,
                                   hidden_dim=16, dim_feedforward=32, camera_names=['camera_right'], enc_layers=1,
                                   dec_layers=1, nheads=4, num_queries=3, kl_weight=1, lr=1e-4, geom_aux_weight=1.0, **extra))


class ACTResidualTokenTest(TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.state, self.residual = torch.randn(2, 216), torch.randn(2, 16)
        self.images, self.actions = torch.rand(2, 1, 3, 32, 32), torch.randn(2, 3, 216)
        self.pad = torch.zeros(2, 3, dtype=torch.bool)

    def test_default_has_no_residual_weights_and_shared_weights_start_equal(self):
        old, new = policy().state_dict(), policy(residual_tactile_dim=8).state_dict()
        self.assertFalse([k for k in old if 'residual' in k])
        self.assertEqual({k for k in new if k not in old}, {k for k in new if 'residual' in k})
        for key, value in old.items():
            torch.testing.assert_close(new[key], value)

    def test_both_tokens_reach_the_actions_and_get_gradients(self):
        model = policy(residual_tactile_dim=8).eval()
        qpos = torch.cat([self.state, self.residual], 1)
        model(qpos, self.images, self.actions, self.pad)['loss'].backward()
        for layer in model.model.input_proj_residual:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        with torch.inference_mode():
            base = model(qpos, self.images)
            self.assertEqual(base.shape, self.actions.shape)
            for side in (slice(216, 224), slice(224, 232)):
                changed = qpos.clone()
                changed[:, side] += 1
                self.assertFalse(torch.allclose(model(changed, self.images), base))
            self.assertEqual(model.sample_action_chunks(qpos[:1], self.images[:1], 2).shape, (2, 3, 216))

    def test_missing_features_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'residual tactile tokens'):
            policy(residual_tactile_dim=8).eval()(self.state, self.images)
