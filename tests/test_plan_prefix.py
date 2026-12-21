import sys
from pathlib import Path
from unittest import TestCase

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from policy import ACTPolicy

CFG = dict(state_dim=216, separate_tactile_token=True, device='cpu', pretrained_backbone=False, hidden_dim=16,
           dim_feedforward=32, camera_names=['camera_right'], enc_layers=1, dec_layers=1, nheads=4, num_queries=6,
           kl_weight=1, lr=1e-3)


def policy(seed=3, **extra):
    torch.manual_seed(seed)
    return ACTPolicy(dict(CFG, **extra), model_argv=[])


class PlanPrefixTest(TestCase):
    def test_other_weights_start_as_without_the_prefix(self):
        plain, prefixed = policy().state_dict(), policy(plan_prefix_len=4).state_dict()
        self.assertEqual(set(prefixed) - set(plain), {'model.input_proj_plan.weight', 'model.input_proj_plan.bias',
                                                      'model.plan_absent', 'model.plan_pos_embed.weight'})
        for key, value in plain.items():
            torch.testing.assert_close(prefixed[key], value)

    def test_teacher_plan(self):
        p = policy(plan_prefix_len=4, plan_prefix_drop=0.3)
        actions = torch.randn(4000, 6, 216)
        is_pad = torch.zeros(4000, 6, dtype=torch.bool)
        is_pad[:, 2:] = torch.rand(4000, 1) < 0.5          # half of the chunks end after two steps
        plan, valid = p.teacher_plan(actions, is_pad)
        self.assertEqual(plan.shape, (4000, 4, 18))
        given = valid.sum(1)
        self.assertTrue((valid[:, 1:] <= valid[:, :-1]).all())             # a prefix: no gap
        self.assertFalse((valid & is_pad[:, :4]).any())                    # never a padded step
        self.assertAlmostEqual((given[~is_pad[:, 2]] == 0).float().mean().item(), 0.3, delta=0.04)
        self.assertEqual(set(given[~is_pad[:, 2]].tolist()), {0, 1, 2, 3, 4})
        torch.testing.assert_close(plan[valid], actions[:, :4, :18][valid])
        self.assertEqual(plan[~valid].abs().max().item(), 0)

    def test_plan_changes_the_chunk_and_absent_steps_do_not(self):
        p = policy(plan_prefix_len=4).eval()
        state, image = torch.randn(2, 216), torch.rand(2, 1, 3, 32, 32)
        plan = torch.randn(2, 4, 18)
        with torch.inference_mode():
            none = p(state, image)
            torch.testing.assert_close(p(state, image, plan=plan, plan_valid=torch.zeros(2, 4, dtype=torch.bool)), none)
            full = p(state, image, plan=plan)
            self.assertGreater((full - none).abs().max().item(), 1e-4)
            # a shorter plan = the same steps followed by absent ones; values behind the mask are ignored
            mask = torch.tensor([[True, True, False, False]] * 2)
            torch.testing.assert_close(p(state, image, plan=plan[:, :2]), p(state, image, plan=plan + ~mask[..., None] * 9., plan_valid=mask))
            torch.testing.assert_close(p.predict_chunk(state, image, plan=plan), full)
            with self.assertRaises(ValueError):
                p(state, image, plan=torch.randn(2, 5, 18))
            with self.assertRaises(ValueError):
                policy().eval()(state, image, plan=plan)

    def test_training_uses_the_plan(self):
        """Every chunk is one random constant: only the plan tells which. Without a plan the loss cannot fall."""
        final = {}
        for drop in (0., 1.):
            p = policy(plan_prefix_len=4, plan_prefix_drop=drop).train()
            optimizer = p.configure_optimizers()
            torch.manual_seed(0)
            state, image = torch.randn(8, 216), torch.rand(8, 1, 3, 32, 32)
            is_pad = torch.zeros(8, 6, dtype=torch.bool)
            for _ in range(200):
                actions = torch.randn(8, 1, 1).expand(8, 6, 216).contiguous()
                loss = p(state, image, actions, is_pad)
                optimizer.zero_grad()
                loss['loss'].backward()
                optimizer.step()
            self.assertEqual(set(loss), {'l1', 'kl', 'loss', 'l1_free', 'l1_plan'})
            final[drop] = loss
        self.assertLess(final[0.]['l1'].item(), 0.5 * final[1.]['l1'].item())
        self.assertLess(final[0.]['l1_free'].item(), 0.5 * final[1.]['l1_free'].item())   # also the steps after the plan
        self.assertEqual(final[1.]['l1_plan'].item(), 0)                                   # no step had a plan
