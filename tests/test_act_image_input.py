from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torchvision.transforms import Normalize

from src.image_input import ACTImageInput, training_image_config


class ACTImageInputTest(unittest.TestCase):
    def test_modes_on_a_padded_split(self):
        pixels = np.zeros((2, 3, 1, 1, 3), dtype=np.uint8)
        pixels[:, :, 0, 0, 2] = [[0, 255, 42], [0, 0, 255]]
        dataset = SimpleNamespace(images={'camera_right': pixels}, lengths=[2, 3])
        # Batch and camera axes precede the three image channels.
        image = torch.tensor([1.0, 1.0, 0.5]).reshape(1, 1, 3, 1, 1).expand(2, 1, 3, 2, 2)
        for mode, channels in [('sock_only', [1., 0., 0.]), ('sock_foot', [1., 1., 0.]),
                               ('sock_foot_luma', [1., 1., (0.5 - 0.4) / np.sqrt(0.24)])]:
            with self.subTest(mode=mode):
                config = training_image_config(mode, dataset)
                transformed = ACTImageInput(config)(image)
                expected = image.new_tensor(channels).reshape(1, 1, 3, 1, 1).expand_as(image)
                torch.testing.assert_close(transformed, expected)
        self.assertEqual(image[0, 0, 2, 0, 0].item(), 0.5)

    def test_rgb_and_legacy_checkpoints(self):
        image = torch.rand(2, 1, 3, 4, 5)
        expected = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(image)
        for config in ({}, training_image_config('rgb', None)):
            torch.testing.assert_close(ACTImageInput(config)(image), expected)

    def test_depth_values_survive_and_only_luminance_is_standardized(self):
        pixels = np.array([[0, 127, 64], [80, 0, 192], [255, 255, 255]],
                          dtype=np.uint8).reshape(1, 3, 1, 1, 3)
        dataset = SimpleNamespace(images={'camera_right': pixels}, lengths=[2])
        config = training_image_config('sock_foot_depth_luma', dataset)
        image = torch.from_numpy(pixels[:, :2]).permute(0, 1, 4, 2, 3).float() / 255
        result = ACTImageInput(config)(image)
        torch.testing.assert_close(result[:, :, :2], image[:, :, :2])
        torch.testing.assert_close(result[0, :, 2, 0, 0], torch.tensor([-1., 1.]))
