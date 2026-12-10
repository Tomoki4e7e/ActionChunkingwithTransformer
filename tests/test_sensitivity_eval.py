from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sensitivity_eval import control_masks, fill


class SensitivityEvalTest(unittest.TestCase):
    def test_fill_changes_only_the_mask_neighbourhood(self):
        torch.manual_seed(0)
        image = torch.rand(3, 64, 96)
        mask = torch.zeros(64, 96, dtype=torch.bool)
        mask[20:40, 30:60] = True
        for how in ('blur', 'mean'):
            out = fill(image, mask, how)
            self.assertTrue(torch.equal(out[:, :17], image[:, :17]))   # 2 px feather + margin
            self.assertTrue(torch.equal(out[:, :, :27], image[:, :, :27]))
            self.assertGreater((out[:, 22:38, 32:58] - image[:, 22:38, 32:58]).abs().mean().item(), 0.1)

    def test_controls_have_same_area_and_avoid_the_protected_region(self):
        protected = torch.zeros(60, 80, dtype=torch.bool)
        protected[10:25, 20:40] = True
        controls = control_masks(protected, 3, torch.Generator().manual_seed(0))
        self.assertEqual(len(controls), 3)
        for mask in controls:
            self.assertGreaterEqual(mask.sum().item(), 0.8 * protected.sum().item())
            self.assertLessEqual((mask & protected).sum().item(), 0.1 * protected.sum().item())

    def test_controls_are_reproducible(self):
        protected = torch.zeros(60, 80, dtype=torch.bool)
        protected[10:25, 20:40] = True
        a = control_masks(protected, 2, torch.Generator().manual_seed(5))
        b = control_masks(protected, 2, torch.Generator().manual_seed(5))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))


if __name__ == '__main__':
    unittest.main()
