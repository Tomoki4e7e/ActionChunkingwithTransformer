"""Mask-guided region recoloring for ACT RGB training (stage B of the data_aug plan).

Masks are used only here, during training; the policy still sees plain RGB at inference.
Each region gets a new color while keeping its own shading (folds, the opening's shadow, the
edges), so the encoder cannot rely on the garment being black, the body being beige or the table
being brown, but still sees shape and structure:

  garment (sock mask): random color and brightness            -> no garment-color shortcut
  body (foot mask):    random muted color, brightness change   -> no skin/mannequin-color shortcut
  background:          solid color or smooth color texture     -> only when a robot mask exists,
                       (everything not garment/body/robot)        otherwise the arms would be painted

Recoloring: out = color * clamp(luma / mean_luma_of_region), blended with a slightly feathered
mask. Runs on CPU in the DataLoader workers on (3, H, W) float images in [0, 1], before stage A.

Stage C-2 (occlude, below) erases rectangles and pastes distractor objects outside the protected
region (gripper + garment-body contact zone); it needs a gripper mask.
"""
from dataclasses import dataclass
import colorsys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

LUMA = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)


@dataclass(frozen=True)
class MaskAugmentConfig:
    p_garment: float = 0.6
    garment_value: tuple = (0.15, 0.85)     # HSV value of the new garment color.
    garment_saturation: tuple = (0.0, 0.9)
    p_body: float = 0.5
    body_value: tuple = (0.35, 0.95)
    body_saturation: tuple = (0.05, 0.6)
    p_background: float = 0.8
    p_background_texture: float = 0.5        # Otherwise a solid (shaded) color.
    background_value: tuple = (0.15, 0.95)
    shading_clip: tuple = (0.3, 2.5)        # Limits on luma / mean_luma, keeps highlights and shadows sane.
    feather: int = 3                         # Box-blur size of the mask edge, in pixels (odd; 1 = hard edge).


def _uniform(low, high):
    return low + (high - low) * torch.rand(()).item()


def random_color(saturation, value):
    rgb = colorsys.hsv_to_rgb(torch.rand(()).item(), _uniform(*saturation), _uniform(*value))
    return torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)


def unpack(packed, width):
    """Packed (H, ceil(W/8)) uint8 bits -> (H, W) bool tensor."""
    bits = torch.from_numpy(packed.copy() if not packed.flags.writeable else packed)
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
    return ((bits[..., None] >> shifts) & 1).flatten(-2)[..., :width].bool()


def feathered(mask, size):
    alpha = mask.float()[None, None]
    if size > 1:
        alpha = F.avg_pool2d(alpha, size, stride=1, padding=size // 2, count_include_pad=False)
    return alpha[0]


def shading(image, mask, clip):
    luma = (image * LUMA).sum(0, keepdim=True)
    mean = luma[0][mask].mean().clamp_min(1e-3)
    return (luma / mean).clamp(*clip)


def smooth_texture(height, width):
    """Low-frequency random color field, like a patterned surface."""
    cells = int(torch.randint(2, 9, ()).item())
    field = torch.rand(1, 3, cells, cells + 1)
    return F.interpolate(field, size=(height, width), mode='bicubic', align_corners=False)[0].clamp(0, 1)


def recolor(image, mask, color, cfg):
    if not mask.any():
        return image
    alpha = feathered(mask, cfg.feather)
    painted = (color * shading(image, mask, cfg.shading_clip)).clamp(0, 1)
    return torch.lerp(image, painted, alpha)


def augment_regions(image, masks, cfg=MaskAugmentConfig()):
    """Return a recolored copy. masks: dict with bool (H, W) 'garment', 'body', optional 'robot'."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f'Expected a (3, H, W) RGB image, got {tuple(image.shape)}')
    garment, body, robot = masks['garment'], masks['body'], masks.get('robot')
    out = image
    if robot is not None and torch.rand(()).item() < cfg.p_background:
        background = ~(garment | body | robot)
        if torch.rand(()).item() < cfg.p_background_texture:
            color = smooth_texture(*image.shape[1:]) * _uniform(*cfg.background_value) * 1.4
        else:
            color = random_color((0.0, 1.0), cfg.background_value)
        out = recolor(out, background, color, cfg)
    if torch.rand(()).item() < cfg.p_garment:
        out = recolor(out, garment, random_color(cfg.garment_saturation, cfg.garment_value), cfg)
    if torch.rand(()).item() < cfg.p_body:
        out = recolor(out, body, random_color(cfg.body_saturation, cfg.body_value), cfg)
    return out


# --- Stage C-2: occlusion outside the protected region ------------------------------------------
# The policy must keep working when anything except the grasp target is hidden or cluttered, so
# random rectangles are erased and random objects pasted everywhere except the protected region:
#   gripper (dilated)  +  interaction zone = where garment and body meet (the opening being dressed),
#   or the whole garment when they do not touch yet.
# Nothing is task-specific: the regions are generic gripper / garment / body masks.


@dataclass(frozen=True)
class OcclusionAugmentConfig:
    p_erase: float = 0.4                    # Combined with B and A, 0.5 / up to 3 shapes was too destructive.
    erase_count: tuple = (1, 2)
    erase_area: tuple = (0.02, 0.10)       # Fraction of the image per rectangle.
    erase_aspect: tuple = (0.3, 3.3)
    p_distractor: float = 0.4
    distractor_count: tuple = (1, 2)
    distractor_area: tuple = (0.01, 0.06)
    gripper_margin: int = 8                 # px dilation of the gripper mask (at training resolution).
    contact_radius: int = 6                 # garment and body closer than this count as touching.
    interaction_margin: int = 8             # px dilation of the garment-body contact zone.
    feather: int = 3


def dilate(mask, radius):
    if radius <= 0:
        return mask
    # OpenCV: torch max_pool2d with a 13-17 px window took 3-35 ms per call on a DataLoader worker.
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return torch.from_numpy(cv2.dilate(mask.numpy().astype(np.uint8), kernel) > 0)


def protected_region(masks, cfg=OcclusionAugmentConfig()):
    """Pixels C-2 must never touch: dilated gripper + garment-body contact zone (or whole garment)."""
    garment, body = masks['garment'], masks['body']
    contact = dilate(garment, cfg.contact_radius) & dilate(body, cfg.contact_radius)
    interaction = dilate(contact if contact.any() else garment, cfg.interaction_margin)
    return interaction | dilate(masks['gripper'], cfg.gripper_margin)


def _box(height, width, area, aspect):
    target = _uniform(*area) * height * width
    ratio = torch.exp(torch.empty(()).uniform_(*map(float, torch.log(torch.tensor(aspect))))).item()
    h = max(2, min(height, int(round((target * ratio) ** 0.5))))
    w = max(2, min(width, int(round((target / ratio) ** 0.5))))
    top = int(torch.randint(0, height - h + 1, ()).item())
    left = int(torch.randint(0, width - w + 1, ()).item())
    return top, left, h, w


def _fill(image, h, w):
    kind = int(torch.randint(0, 3, ()).item())
    if kind == 0:  # flat color
        return torch.rand(3, 1, 1).expand(3, h, w)
    if kind == 1:  # noise
        return torch.rand(3, h, w)
    # heavily blurred copy of the image (looks like an out-of-focus object)
    small = F.interpolate(image[None], size=(max(2, h // 8), max(2, w // 8)), mode='area')
    return F.interpolate(small, size=(h, w), mode='bilinear', align_corners=False)[0]


def _distractor(height, width, cfg):
    """Soft-edged shaded blob (ellipse or rotated rectangle) with a random color: (alpha, rgb)."""
    top, left, h, w = _box(height, width, cfg.distractor_area, (0.4, 2.5))
    ys = torch.linspace(-1, 1, h).view(h, 1)
    xs = torch.linspace(-1, 1, w).view(1, w)
    if torch.rand(()).item() < 0.5:
        shape = (xs ** 2 + ys ** 2) <= 1
    else:
        angle = _uniform(0, 3.1416)
        c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
        shape = ((xs * c + ys * s).abs() <= 0.7) & ((-xs * s + ys * c).abs() <= 0.7)
    alpha = torch.zeros(height, width)
    alpha[top:top + h, left:left + w] = feathered(shape, cfg.feather)
    gradient = 0.75 + 0.5 * (xs * _uniform(-1, 1) + ys * _uniform(-1, 1)).clamp(-1, 1) / 2
    color = torch.zeros(3, height, width)
    color[:, top:top + h, left:left + w] = (random_color((0.0, 1.0), (0.1, 1.0)) * gradient).clamp(0, 1)
    return alpha, color


def occlude(image, masks, cfg=OcclusionAugmentConfig()):
    """Return a copy with random erasing / distractors outside the protected region.
    masks: bool (H, W) 'garment', 'body', 'gripper'."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f'Expected a (3, H, W) RGB image, got {tuple(image.shape)}')
    height, width = image.shape[1:]
    free = (~protected_region(masks, cfg)).float()
    out = image.clone()
    if torch.rand(()).item() < cfg.p_erase:
        for _ in range(int(torch.randint(cfg.erase_count[0], cfg.erase_count[1] + 1, ()).item())):
            top, left, h, w = _box(height, width, cfg.erase_area, cfg.erase_aspect)
            alpha = free[top:top + h, left:left + w]
            patch = out[:, top:top + h, left:left + w]
            out[:, top:top + h, left:left + w] = torch.lerp(patch, _fill(image, h, w), alpha)
    if torch.rand(()).item() < cfg.p_distractor:
        for _ in range(int(torch.randint(cfg.distractor_count[0], cfg.distractor_count[1] + 1, ()).item())):
            alpha, color = _distractor(height, width, cfg)
            out = torch.lerp(out, color, alpha * free)
    return out
