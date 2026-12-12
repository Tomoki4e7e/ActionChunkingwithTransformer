"""Mask-free RGB augmentation for ACT training (stage A of docs/data_aug.md).

Applied per sample, on CPU, to float images in [0, 1] shaped (3, H, W), before the
ImageNet normalization in ACTImageInput. Every operation acts on the whole image, so the
spatial relation between grippers, garment and body is preserved.

Geometry is asymmetric on purpose: the sock opening sits near the top edge of the head
camera, so content may move down freely but only a little up, and rotation/scaling are
anchored near the top of the frame so that region barely moves.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms import functional as TF


@dataclass(frozen=True)
class RGBAugmentConfig:
    p: float = 0.8                      # Probability that a sample is augmented at all.
    # Geometry, in pixels of the stored image (320 x 240).
    shift_x: float = 12.0
    shift_up: float = 4.0               # Content moving up: limited, keeps the top edge in view.
    shift_down: float = 12.0
    rotate_deg: float = 3.0
    scale: tuple = (0.95, 1.05)
    anchor: tuple = (0.5, 0.15)         # Rotation/scale center as a fraction of (W, H).
    # Photometric.
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.4
    hue: float = 0.05
    gamma: tuple = (0.7, 1.4)
    channel_gain: float = 0.15          # White balance: each RGB gain in 1 +/- this.
    # Degradations.
    p_blur: float = 0.3
    blur_sigma: tuple = (0.1, 1.5)
    p_noise: float = 0.5
    noise_std: float = 0.03
    p_jpeg: float = 0.3
    jpeg_quality: tuple = (40, 95)
    # Cast shadows (stage C-1): soft dark blobs anywhere, including over the garment and grippers,
    # as people, arms or lamps would cast them. Off by default so --rgb_aug keeps its meaning.
    p_shadow: float = 0.0
    shadow_darkness: tuple = (0.45, 0.85)   # Multiplier inside the shadow.
    shadow_softness: tuple = (5.0, 25.0)    # Edge blur sigma in pixels.


GEOMETRY_FIELDS = ('shift_x', 'shift_up', 'shift_down', 'rotate_deg', 'scale', 'anchor')


def parse_geometry(text, base=None):
    """'shift_x=4.9,shift_up=3.3,...,scale=0.979:1.021,anchor=0.5:0.5' -> RGBAugmentConfig with only the
    geometric fields replaced (size them with src/camera_alignment.py). Pairs are written a:b."""
    from dataclasses import replace
    values = {}
    for item in filter(None, (part.strip() for part in text.split(','))):
        key, _, value = item.partition('=')
        key = key.strip()
        if key not in GEOMETRY_FIELDS or not value:
            raise ValueError(f'--rgb_aug_geometry: expected key=value with key in {GEOMETRY_FIELDS}, got {item!r}')
        numbers = tuple(float(v) for v in value.split(':'))
        if key in ('scale', 'anchor'):
            if len(numbers) != 2:
                raise ValueError(f'--rgb_aug_geometry: {key} needs two values a:b, got {value!r}')
            values[key] = numbers
        else:
            if len(numbers) != 1 or numbers[0] < 0:
                raise ValueError(f'--rgb_aug_geometry: {key} needs one non-negative value, got {value!r}')
            values[key] = numbers[0]
    if 'scale' in values and not 0 < values['scale'][0] <= values['scale'][1]:
        raise ValueError(f'--rgb_aug_geometry: scale must be 0 < low <= high, got {values["scale"]}')
    return replace(base or RGBAugmentConfig(), **values)


def _uniform(low, high):
    return low + (high - low) * torch.rand(()).item()


def random_affine(image, cfg, extra=None):
    """Shift, rotate and scale with border replication (no black corners). `extra` (C, H, W)
    channels, e.g. a mask, get the same warp (bilinear, zero padding) and are returned too."""
    _, height, width = image.shape
    angle = math.radians(_uniform(-cfg.rotate_deg, cfg.rotate_deg))
    scale = _uniform(*cfg.scale)
    tx = _uniform(-cfg.shift_x, cfg.shift_x)
    ty = _uniform(-cfg.shift_up, cfg.shift_down)
    # Output pixel p samples input at A^-1 (p - c - t) + c, where A = scale * rotation about c.
    cx, cy = cfg.anchor[0] * (width - 1), cfg.anchor[1] * (height - 1)
    cos, sin = math.cos(angle) / scale, math.sin(angle) / scale
    inverse = torch.tensor([[cos, sin], [-sin, cos]], dtype=torch.float32)
    offset = torch.tensor([cx, cy]) - inverse @ torch.tensor([cx + tx, cy + ty])
    # Convert the pixel-space map to grid_sample's normalized coordinates (align_corners=True).
    to_norm = torch.diag(torch.tensor([2 / (width - 1), 2 / (height - 1)]))
    from_norm = torch.diag(torch.tensor([(width - 1) / 2, (height - 1) / 2]))
    theta_linear = to_norm @ inverse @ from_norm
    theta_offset = to_norm @ (inverse @ torch.tensor([(width - 1) / 2, (height - 1) / 2]) + offset) - 1
    theta = torch.cat([theta_linear, theta_offset[:, None]], dim=1)[None]
    grid = F.affine_grid(theta, (1, *image.shape), align_corners=True)
    image = F.grid_sample(image[None], grid, mode='bilinear', padding_mode='border', align_corners=True)[0]
    if extra is None:
        return image
    return image, F.grid_sample(extra[None], grid, mode='bilinear', padding_mode='zeros', align_corners=True)[0]


def random_color(image, cfg):
    ops = [
        lambda x: TF.adjust_brightness(x, _uniform(1 - cfg.brightness, 1 + cfg.brightness)),
        lambda x: TF.adjust_contrast(x, _uniform(1 - cfg.contrast, 1 + cfg.contrast)),
        lambda x: TF.adjust_saturation(x, _uniform(1 - cfg.saturation, 1 + cfg.saturation)),
        lambda x: TF.adjust_hue(x, _uniform(-cfg.hue, cfg.hue)),
    ]
    for index in torch.randperm(len(ops)).tolist():
        image = ops[index](image)
    gain = 1 + (torch.rand(3, 1, 1) * 2 - 1) * cfg.channel_gain
    image = (image * gain).clamp_(0, 1)
    return image.pow_(_uniform(*cfg.gamma))


def random_shadow(image, cfg):
    """Darken a random soft-edged region: a smooth random field thresholded and blurred."""
    _, height, width = image.shape
    cells = int(torch.randint(2, 6, ()).item())
    field = F.interpolate(torch.rand(1, 1, cells, cells + 1), size=(height, width), mode='bicubic',
                          align_corners=False)[0]
    coverage = _uniform(0.15, 0.5)  # Fraction of the image in shadow.
    mask = (field > torch.quantile(field.flatten(), 1 - coverage)).float()
    # Blur at 1/4 resolution and upsample: same soft edge, ~20x cheaper than a full-size wide kernel.
    sigma = _uniform(*cfg.shadow_softness) / 4
    kernel = 2 * math.ceil(2 * sigma) + 1
    small = F.interpolate(mask[None], scale_factor=0.25, mode='area')
    small = TF.gaussian_blur(small, [kernel, kernel], [sigma, sigma])
    mask = F.interpolate(small, size=(height, width), mode='bilinear', align_corners=False)[0]
    darkness = _uniform(*cfg.shadow_darkness)
    return image * (1 - (1 - darkness) * mask)


def random_degrade(image, cfg):
    if torch.rand(()).item() < cfg.p_blur:
        sigma = _uniform(*cfg.blur_sigma)
        kernel = 2 * math.ceil(2 * sigma) + 1
        image = TF.gaussian_blur(image, [kernel, kernel], [sigma, sigma])
    if torch.rand(()).item() < cfg.p_noise:
        image = image + torch.randn_like(image) * _uniform(0, cfg.noise_std)
    image = image.clamp(0, 1)
    if torch.rand(()).item() < cfg.p_jpeg:
        quality = int(round(_uniform(*cfg.jpeg_quality)))
        encoded = encode_jpeg(image.mul(255).round_().to(torch.uint8), quality=quality)
        image = decode_jpeg(encoded).float().div_(255)
    return image


def augment_rgb(image, cfg=RGBAugmentConfig(), extra=None):
    """Return an augmented copy of a (3, H, W) float image in [0, 1]. With `extra` (C, H, W),
    return (image, extra) where extra received the same geometric transform (and nothing else)."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f'Expected a (3, H, W) RGB image, got {tuple(image.shape)}')
    if torch.rand(()).item() >= cfg.p:
        return image if extra is None else (image, extra)
    if extra is None:
        image = random_affine(image, cfg)
    else:
        image, extra = random_affine(image, cfg, extra)
    if torch.rand(()).item() < cfg.p_shadow:
        image = random_shadow(image, cfg)
    image = random_color(image, cfg)
    image = random_degrade(image, cfg)
    return image if extra is None else (image, extra)
