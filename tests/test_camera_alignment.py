import unittest

import cv2
import numpy as np
import torch

from src.camera_alignment import fit, recommend
from src.rgb_augment import RGBAugmentConfig, parse_geometry, random_affine


def scene(h=240, w=320, seed=0):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3)
    return (g - g.min()) / (g.max() - g.min())


class CameraAlignmentTest(unittest.TestCase):
    def test_fit_recovers_shift_and_rotation_at_region_centre(self):
        ref = scene()
        center = (160.0, 182.0)
        m = cv2.getRotationMatrix2D(center, 0.6, 1.0)  # rotate about the region centre ...
        m[:, 2] += (2.0, -1.5)                         # ... then shift
        moved = cv2.warpAffine(ref, m, (320, 240), borderMode=cv2.BORDER_REFLECT)
        mask = np.zeros(ref.shape, np.uint8)
        mask[125:240, 70:250] = 1
        dx, dy, rot, scale, cc = fit(ref, moved, mask, center)
        # fit reports the motion of the image content relative to the reference.
        self.assertAlmostEqual(dx, 2.0, delta=0.2)
        self.assertAlmostEqual(dy, -1.5, delta=0.2)
        self.assertAlmostEqual(abs(rot), 0.6, delta=0.1)
        self.assertAlmostEqual(scale, 1.0, delta=0.005)
        self.assertGreater(cc, 0.95)

    def test_recommend_is_symmetric_with_margin_and_floor(self):
        rows = [(0, 0, 0, 1), (3, 1, 0.2, 1), (1, -1, -0.2, 1)]
        text, spread = recommend(rows, margin=1.5)
        cfg = parse_geometry(text)
        self.assertAlmostEqual(cfg.shift_x, 3.0, places=1)      # (3 - 1) * 1.5
        self.assertEqual(cfg.shift_up, cfg.shift_down)
        self.assertEqual(cfg.shift_up, 2.0)                     # floor
        self.assertEqual(cfg.rotate_deg, 0.5)                   # floor
        self.assertEqual(cfg.anchor, (0.5, 0.5))

    def test_parse_geometry_changes_only_geometry(self):
        base = RGBAugmentConfig(p_shadow=0.3)
        cfg = parse_geometry('shift_x=4.9,shift_up=3.3,shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5', base)
        self.assertEqual((cfg.shift_x, cfg.shift_up, cfg.shift_down, cfg.rotate_deg), (4.9, 3.3, 3.3, 1.15))
        self.assertEqual(cfg.scale, (0.979, 1.021))
        self.assertEqual(cfg.p_shadow, 0.3)
        self.assertEqual(cfg.brightness, base.brightness)
        for bad in ('shift_x', 'color=1', 'scale=1.1', 'scale=1.1:0.9', 'shift_up=-1'):
            with self.assertRaises(ValueError):
                parse_geometry(bad)

    def test_parsed_ranges_bound_the_warp(self):
        torch.manual_seed(0)
        cfg = parse_geometry('shift_x=4,shift_up=3,shift_down=3,rotate_deg=0,scale=1:1,anchor=0.5:0.5')
        image = torch.zeros(3, 240, 320)
        image[:, 120, 160] = 1
        for _ in range(50):
            y, x = np.unravel_index(int(random_affine(image, cfg)[0].argmax()), (240, 320))
            self.assertLessEqual(abs(int(x) - 160), 4)
            self.assertLessEqual(abs(int(y) - 120), 3)


if __name__ == '__main__':
    unittest.main()
