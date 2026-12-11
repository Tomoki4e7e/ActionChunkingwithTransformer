from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from detr.models.detr_vae import drop_token


class StateDropoutTest(unittest.TestCase):
    def test_zero_probability_is_identity(self):
        token = torch.randn(4, 8)
        self.assertIs(drop_token(token, 0.0), token)

    def test_whole_tokens_are_dropped_at_the_given_rate(self):
        torch.manual_seed(0)
        out = drop_token(torch.ones(20000, 8), 0.3)
        rows = out.sum(1)
        self.assertTrue(bool(((rows == 0) | (rows == 8)).all()))   # a token is kept or dropped whole
        self.assertAlmostEqual((rows == 0).float().mean().item(), 0.3, delta=0.02)

    def test_gradient_flows_through_kept_tokens(self):
        token = torch.ones(64, 4, requires_grad=True)
        drop_token(token, 0.5).sum().backward()
        kept = token.grad.sum(1)
        self.assertTrue(bool(((kept == 0) | (kept == 4)).all()))


if __name__ == '__main__':
    unittest.main()
