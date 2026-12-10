from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.mask_augment import OcclusionAugmentConfig, occlude, protected_region
from src.utils import EpisodicDataset, get_norm_stats

ALWAYS = OcclusionAugmentConfig(p_erase=1, p_distractor=1, erase_count=(3, 3), erase_area=(0.1, 0.2),
                                distractor_count=(3, 3), distractor_area=(0.05, 0.1))


def masks(h=60, w=80, touching=True):
    garment = torch.zeros(h, w, dtype=torch.bool); garment[10:30, 30:50] = True
    body = torch.zeros(h, w, dtype=torch.bool)
    if touching:
        body[30:50, 32:48] = True   # Body directly below the garment: contact along row 30.
    else:
        body[45:58, 60:75] = True
    gripper = torch.zeros(h, w, dtype=torch.bool); gripper[12:18, 5:12] = True
    return {'garment': garment, 'body': body, 'gripper': gripper}


class OcclusionAugmentTest(unittest.TestCase):
    def test_protected_region_covers_gripper_and_contact_only(self):
        m = masks()
        region = protected_region(m)
        self.assertTrue(region[m['gripper']].all())
        self.assertTrue(region[28:33, 34:46].all())        # Garment-body contact zone.
        self.assertFalse(region[10:14, 30:50].all())       # Far part of the garment is not protected.
        self.assertFalse(region[0:5, 60:80].any())         # Background.

    def test_whole_garment_protected_when_body_not_touching(self):
        m = masks(touching=False)
        region = protected_region(m)
        self.assertTrue(region[m['garment']].all())
        self.assertFalse(region[m['body']].all())

    def test_protected_pixels_never_change_and_something_else_does(self):
        m = masks()
        region = protected_region(m)
        changed = torch.zeros_like(region)
        for seed in range(20):
            torch.manual_seed(seed)
            image = torch.rand(3, 60, 80)
            out = occlude(image, m, ALWAYS)
            self.assertTrue(torch.equal(out[:, region], image[:, region]))
            self.assertGreaterEqual(out.min().item(), 0.0)
            self.assertLessEqual(out.max().item(), 1.0)
            changed |= (out != image).any(0)
        self.assertGreater(changed[~region].float().mean().item(), 0.3)

    def test_never_applied_returns_same_image(self):
        image = torch.rand(3, 60, 80)
        out = occlude(image, masks(), OcclusionAugmentConfig(p_erase=0, p_distractor=0))
        self.assertTrue(torch.equal(out, image))

    def test_dataset_requires_gripper_mask_and_is_train_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.full((1, 3, 60, 80, 3), 60, dtype=np.uint8)
            m = masks()
            for mode in ('train', 'test'):
                (root / mode).mkdir()
                np.save(root / mode / 'robot_states.npy', np.ones((1, 3, 1)))
                np.save(root / mode / 'camera.npy', pixels)
            stats = get_norm_stats(root)
            for name, region in (('sock', 'garment'), ('foot', 'body')):
                packed = np.packbits(m[region].numpy(), axis=-1)
                np.save(root / 'train' / f'camera_{name}.packbits.npy', np.broadcast_to(packed, (1, 3, *packed.shape)))
            with self.assertRaisesRegex(ValueError, 'gripper'):
                EpisodicDataset(root, ['camera'], stats, 'train', occlusion_aug=True)
            packed = np.packbits(m['gripper'].numpy(), axis=-1)
            np.save(root / 'train' / 'camera_gripper.packbits.npy', np.broadcast_to(packed, (1, 3, *packed.shape)))
            plain = torch.from_numpy(pixels[0, 0]).permute(2, 0, 1).float() / 255
            test = EpisodicDataset(root, ['camera'], stats, 'test', occlusion_aug=ALWAYS)
            self.assertTrue(torch.equal(test[0][0][0], plain))
            torch.manual_seed(0)
            image = EpisodicDataset(root, ['camera'], stats, 'train', occlusion_aug=ALWAYS)[0][0][0]
            region = protected_region(m)
            self.assertTrue(torch.equal(image[:, region], plain[:, region]))
            self.assertFalse(torch.equal(image, plain))


if __name__ == '__main__':
    unittest.main()
