from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pretrain_residual_tactile import train_side
from residual_tactile import (SIDES, ResidualTactileConfig, SideEncoder, VectorQuantizer, causal_savgol, gaussian_nll,
                              history, load_side, save_side)


def episode(seed, t=60):
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(t, 216))
    states[:, 36:] = 34000 + rng.normal(0, 2, (t, 180))
    states[:, [7, 16]] = np.where(np.arange(t) < 20, .05, 0.)[:, None]
    states[20:, 36:] += 300 * rng.normal(size=180)
    return states


class ResidualTactileTest(unittest.TestCase):
    def test_history_is_oldest_first_and_repeats_the_first_frame(self):
        out = history(torch.arange(4.)[:, None], 3)[..., 0]
        self.assertEqual(out.tolist(), [[0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 2, 3]])

    def test_causal_filter_matches_the_controller(self):
        from scipy.signal import savgol_coeffs
        x = np.random.default_rng(0).normal(size=(50, 3))
        out = causal_savgol(x, 15)
        np.testing.assert_allclose(out[30], savgol_coeffs(15, 2, pos=14, use='dot') @ x[16:31])
        changed = x.copy()
        changed[31:] += 100
        np.testing.assert_allclose(causal_savgol(changed, 15)[:31], out[:31])

    def test_features_ignore_the_future_and_the_other_side(self):
        states = torch.tensor(episode(0))
        for side, other in (('left', 'right'), ('right', 'left')):
            model = SideEncoder(side, ResidualTactileConfig()).eval()
            h = model(states)['h']
            future = states.clone()
            future[40:] += 50
            torch.testing.assert_close(model(future)['h'][:40], h[:40])
            swapped = states.clone()
            swapped[:, SIDES[other]['tactile']] += 500 * torch.rand(60, 90)
            swapped[:, list(SIDES[other]['force'])] += 5
            torch.testing.assert_close(model(swapped)['h'], h)
            own = states.clone()
            own[30:, list(SIDES[side]['force'])] += 5
            self.assertFalse(torch.allclose(model(own)['h'], h))

    def test_no_subtraction_does_not_use_the_force(self):
        states = torch.tensor(episode(0))
        model = SideEncoder('left', ResidualTactileConfig(subtract=False)).eval()
        out = model(states)
        torch.testing.assert_close(out['residual'], out['contact'])
        states[:, list(SIDES['left']['force'])] += 5
        torch.testing.assert_close(model(states)['h'], out['h'])

    def test_nll_is_lowest_at_the_true_error(self):
        mu, y = torch.zeros(2, 90), torch.full((2, 90), .5)
        loss = [gaussian_nll(mu, torch.full_like(mu, float(np.log(v))), y).item() for v in (.1, .25, .6)]
        self.assertEqual(int(np.argmin(loss)), 1)

    def test_vq_passes_the_gradient_and_restarts_unused_codes(self):
        torch.manual_seed(0)
        vq = VectorQuantizer(4, 8)
        h = torch.nn.functional.normalize(torch.randn(64, 8), dim=1).requires_grad_()
        q, index, _ = vq(h)
        q.sum().backward()
        torch.testing.assert_close(h.grad, torch.ones_like(h))
        vq.usage[2] = 0
        vq.codebook[2] = -h.detach().mean(0)
        vq(h[:1].detach().repeat(64, 1))
        self.assertGreater(vq.usage[2].item(), 0)
        vq.eval()
        before = vq.codebook.clone()
        vq(h)
        torch.testing.assert_close(vq.codebook, before)

    def test_all_variants_train_and_survive_a_round_trip(self):
        data = {k: [(f'{k}{i}', episode(10 * j + i)) for i in range(4)] for j, k in enumerate(('train', 'eval', 'test'))}
        for config in (ResidualTactileConfig(), ResidualTactileConfig(subtract=False), ResidualTactileConfig(codes=4),
                       ResidualTactileConfig(diagonal_sigma=False), ResidualTactileConfig(direct=True)):
            model, folds, metrics = train_side('right', config, data, 'cpu', 1, 1, 0)
            self.assertEqual(sorted(set(folds.values())), [0, 1, 2, 3])
            with tempfile.TemporaryDirectory() as folder:
                save_side(Path(folder) / 'right.pt', model, folds=folds, metrics=metrics)
                loaded, info = load_side(Path(folder) / 'right.pt')
            self.assertEqual(info['folds'], folds)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            states = torch.tensor(episode(99))
            with torch.no_grad():
                torch.testing.assert_close(loaded(states)['h'], model(states)['h'])
                self.assertEqual(loaded(states)['h'].shape, (60, config.output_dim))
                if config.direct:
                    out = loaded(states)
                    torch.testing.assert_close(out['h'], out['contact'] - out['mu'])


if __name__ == '__main__':
    unittest.main()
