"""Image preprocessing shared by ACT training and offline inference."""
import numpy as np
from torchvision.transforms import Normalize


UNION_DEPTH_RGB = "union_depth_rgb"
ACTIVE_CHANNELS = {"rgb": 3, UNION_DEPTH_RGB: 3, "sock_only": 1, "sock_foot": 2,
                   "sock_foot_luma": 3, "sock_foot_depth_luma": 3}
RGB_MEAN = [0.485, 0.456, 0.406]
RGB_STD = [0.229, 0.224, 0.225]


def training_image_config(mode, dataset):
    """Fit luminance in loader units (0..1) using only real training frames."""
    mean, std = [0.0] * 3, [1.0] * 3
    if mode in ("rgb", UNION_DEPTH_RGB):
        mean, std = RGB_MEAN, RGB_STD
    elif mode in ("sock_foot_luma", "sock_foot_depth_luma"):
        counts = np.zeros(256, dtype=np.int64)
        for images in dataset.images.values():
            if images.dtype != np.uint8 or images.shape[-1] != 3:
                raise ValueError("Expected uint8 images with channels [sock, foot, luminance]")
            for episode, length in zip(images, dataset.lengths):
                for start in range(0, length, 16):
                    luma = episode[start:min(start + 16, length), ..., 2]
                    counts += np.bincount(luma.ravel(), minlength=256)
        levels = np.arange(256) / 255.0
        mean[2] = float(np.average(levels, weights=counts))
        variance = np.average((levels - mean[2]) ** 2, weights=counts)
        std[2] = float(np.sqrt(variance)) if np.count_nonzero(counts) > 1 else 1.0
    return {"image_mode": mode, "image_mean": mean, "image_std": std}


class ACTImageInput(Normalize):
    def __init__(self, config):
        mode = config.get("image_mode", "rgb")
        if mode == "rgb":
            # Older checkpoints predate configurable inputs.
            super().__init__(config.get("image_mean", RGB_MEAN), config.get("image_std", RGB_STD))
        else:
            super().__init__(config["image_mean"], config["image_std"])
        self.active_channels = ACTIVE_CHANNELS[mode]

    def forward(self, image):
        normalized = super().forward(image)
        if self.active_channels < 3:
            normalized[..., self.active_channels:, :, :] = 0
        return normalized
