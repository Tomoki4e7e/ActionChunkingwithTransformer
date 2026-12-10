from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.mask_augment import MaskAugmentConfig, augment_regions, recolor, unpack
from src.utils import EpisodicDataset, get_norm_stats

ALWAYS = MaskAugmentConfig(p_garment=1, p_body=1, p_background=1)


def masks(h=24, w=36):
    garment = torch.zeros(h, w, dtype=torch.bool); garment[4:12, 4:14] = True
    body = torch.zeros(h, w, dtype=torch.bool); body[4:12, 20:30] = True
    robot = torch.zeros(h, w, dtype=torch.bool); robot[16:22, 2:34] = True
    return {'garment': garment, 'body': body, 'robot': robot}


class MaskAugmentTest(unittest.TestCase):
    def test_unpack_matches_numpy(self):
        bits = np.random.default_rng(0).integers(0, 2, (5, 37)).astype(bool)
        packed = np.packbits(bits, axis=-1)
        packed.flags.writeable = False  # As from a read-only memmap.
        self.assertTrue(torch.equal(unpack(packed, 37), torch.from_numpy(bits)))

    def test_recolor_keeps_outside_and_shading(self):
        torch.manual_seed(0)
        image = torch.rand(3, 24, 36) * 0.2
        mask = masks()['garment']
        out = recolor(image, mask, torch.tensor([0.9, 0.1, 0.1]).view(3, 1, 1), MaskAugmentConfig(feather=1))
        self.assertTrue(torch.equal(out[:, ~mask], image[:, ~mask]))
        luma = lambda x: (x * torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(0)[mask]
        corr = torch.corrcoef(torch.stack([luma(image), luma(out)]))[0, 1]
        self.assertGreater(corr, 0.9)  # Shading pattern survives the color change.

    def test_without_robot_mask_background_is_untouched(self):
        torch.manual_seed(0)
        image = torch.rand(3, 24, 36)
        m = masks(); m.pop('robot')
        out = augment_regions(image, m, ALWAYS)
        near = torch.nn.functional.max_pool2d((m['garment'] | m['body']).float()[None], 5, 1, 2)[0].bool()
        self.assertTrue(torch.equal(out[:, ~near], image[:, ~near]))

    def test_robot_region_is_never_recolored(self):
        torch.manual_seed(0)
        image = torch.rand(3, 24, 36)
        m = masks()
        inner = torch.zeros_like(m['robot']); inner[17:21, 3:33] = True  # Away from feathered edges.
        for _ in range(10):
            out = augment_regions(image, m, ALWAYS)
            self.assertTrue(torch.equal(out[:, inner], image[:, inner]))
            self.assertTrue(out.min() >= 0 and out.max() <= 1)

    def test_dataset_applies_train_only_and_requires_masks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.full((1, 3, 24, 36, 3), 60, dtype=np.uint8)
            m = masks()
            for mode in ('train', 'test'):
                (root / mode).mkdir()
                np.save(root / mode / 'robot_states.npy', np.ones((1, 3, 1)))
                np.save(root / mode / 'camera.npy', pixels)
            stats = get_norm_stats(root)
            with self.assertRaises(ValueError):
                EpisodicDataset(root, ['camera'], stats, 'train', mask_aug=True)
            for name, region in (('sock', 'garment'), ('foot', 'body')):
                packed = np.packbits(m[region].numpy(), axis=-1)
                np.save(root / 'train' / f'camera_{name}.packbits.npy', np.broadcast_to(packed, (1, 3, *packed.shape)))
            plain = torch.from_numpy(pixels[0, 0]).permute(2, 0, 1).float() / 255
            test = EpisodicDataset(root, ['camera'], stats, 'test', mask_aug=ALWAYS)
            self.assertTrue(torch.equal(test[0][0][0], plain))
            train = EpisodicDataset(root, ['camera'], stats, 'train', mask_aug=ALWAYS)
            image = train[0][0][0]
            self.assertFalse(torch.equal(image[:, m['garment']], plain[:, m['garment']]))
            self.assertTrue(torch.equal(image[:, 16:, :], plain[:, 16:, :]))  # No robot mask: background kept.


if __name__ == '__main__':
    unittest.main()
