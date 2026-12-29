"""JEPA for reaching: patch features of the hand / garment region at step s + the joints planned from s to t -> features at t.

The teacher is a fixed image encoder, so nothing can collapse; only the predictor is trained (src/train_jepa_reach.py), on
the first reaches of successful demos. The region is fixed in the image, so it carries no hint about the arm position at t;
the error is then taken over the patches nearest to the measured gripper."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

ROI = (72, 0, 232, 128)     # x0, y0, x1, y1 in the 320 x 240 policy image: both grippers and the opening while reaching
SCALE = 2                   # region enlarged before the encoder: one patch = 16 / 2 = 8 px
JOINTS = 18


class Encoder(nn.Module):
    """ResNet-18 up to layer3 (stride 16, 256 channels), ImageNet weights, never trained."""
    dim, stride = 256, 16

    def __init__(self, pretrained=False):
        super().__init__()
        import torchvision
        net = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(3, 1, 1))
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode=True):
        return self     # BatchNorm statistics must stay fixed

    @torch.inference_mode()
    def forward(self, images):
        """(B, 240, 320, 3) uint8 -> (B, patches, dim), row by row"""
        x0, y0, x1, y1 = ROI
        x = images[:, y0:y1, x0:x1].permute(0, 3, 1, 2).float() / 255
        x = nn.functional.interpolate(x, scale_factor=SCALE, mode='bilinear', align_corners=False)
        return self.body((x - self.mean) / self.std).flatten(2).transpose(1, 2)


def patch_centres():
    """(patches, 2) x, y in the 320 x 240 image, in the order of Encoder.forward"""
    x0, y0, x1, y1 = ROI
    p = Encoder.stride / SCALE
    y, x = np.meshgrid(np.arange(y0 + p / 2, y1, p), np.arange(x0 + p / 2, x1, p), indexing='ij')
    return np.stack([x.ravel(), y.ravel()], 1)


class Predictor(nn.Module):
    def __init__(self, patches, dim=Encoder.dim, horizon=49, width=256, layers=4, heads=8):
        super().__init__()
        self.config = dict(patches=patches, dim=dim, horizon=horizon, width=width, layers=layers, heads=heads)
        self.horizon = horizon
        self.patch = nn.Linear(dim, width)
        self.place = nn.Parameter(torch.randn(1, patches, width) * .02)
        self.start = nn.Linear(JOINTS, width)
        self.action = nn.Linear(2 * JOINTS, width)          # planned joints and their difference from the start
        self.time = nn.Parameter(torch.randn(1, horizon + 1, width) * .02)
        layer = nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=.1, activation='gelu', batch_first=True, norm_first=True)
        self.body = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(width))
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feature, start, actions, steps):
        """feature (B, P, dim) and joints (B, 18) at s, actions (B, H, 18) of steps s+1 .. s+H of which the first `steps` (B,)
        count, all normalised -> feature at s + steps. An untrained predictor returns the feature at s."""
        index = torch.arange(actions.shape[1], device=actions.device)
        memory = torch.cat([self.start(start)[:, None], self.action(torch.cat([actions, actions - start[:, None]], -1))], 1)
        memory = memory + self.time[:, :memory.shape[1]]
        hidden = torch.cat([torch.zeros_like(steps[:, None], dtype=torch.bool), index[None] >= steps[:, None]], 1)
        x = self.patch(feature) + self.place + self.time[0, steps][:, None]
        return feature + self.out(self.body(x, memory, memory_key_padding_mask=hidden))


def near_patches(pixel, count):
    """Mask of the `count` patches nearest to each (B, 2) pixel."""
    distance = ((np.asarray(pixel)[..., None, :] - patch_centres()) ** 2).sum(-1)
    order = np.argsort(distance, axis=-1, kind='stable')[..., :count]
    mask = np.zeros(distance.shape, bool)
    np.put_along_axis(mask, order, True, axis=-1)
    return mask


class Jepa:
    """Encoder + predictor + normalisation from one file, usable without the training data."""

    def __init__(self, path, device):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        self.device, self.meta = device, saved['meta']
        if tuple(self.meta['roi']) != ROI or self.meta['scale'] != SCALE:
            raise ValueError(f'{path}: trained with another image region')
        self.encoder = Encoder().to(device)
        self.encoder.load_state_dict(saved['encoder'])
        self.predictor = Predictor(**saved['config']).to(device).eval()
        self.predictor.load_state_dict(saved['predictor'])
        self.norm = {k: v.to(device) for k, v in saved['norm'].items()}
        self.gripper = saved['gripper']         # joints -> image position, linear (scene_shift_fit.npz)
        self.calibration = saved.get('calibration')

    @torch.inference_mode()
    def encode(self, images):
        x = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return (self.encoder(x) - self.norm['f_mean']) / self.norm['f_std']

    def joints(self, q):
        q = torch.as_tensor(np.asarray(q, np.float32), device=self.device)
        return (q - self.norm['q_mean']) / self.norm['q_std']

    def pixel(self, joints, side):
        arm = slice(0, 7) if side == 'left' else slice(9, 16)
        return np.asarray(joints)[..., arm] @ self.gripper[f'J_{side}'].T + self.gripper[f'b_{side}']

    @torch.inference_mode()
    def predict(self, features, starts, plans):
        """features (B, P, dim) and measured joints (B, 18) at s, plans: list of (h, 18) joints of steps s+1 .. s+h"""
        steps = torch.tensor([len(p) for p in plans], device=self.device)
        actions = np.zeros((len(plans), int(steps.max()), JOINTS), np.float32)
        for i, p in enumerate(plans):
            actions[i, :len(p)] = p
        with torch.autocast(self.device.split(':')[0], dtype=torch.bfloat16, enabled=self.device != 'cpu'):
            out = self.predictor(features, self.joints(starts), self.joints(actions), steps)
        return out.float()

    @torch.inference_mode()
    def error(self, predicted, target, joints_now, side):
        """Mean squared feature error (B,) over the patches nearest to the measured gripper"""
        mask = near_patches(self.pixel(joints_now, side), self.meta['near'])
        mask = torch.as_tensor(mask, device=self.device).float()
        return (((predicted - target) ** 2).mean(-1) * mask).sum(-1) / mask.sum(-1)


class JepaScorer:
    """Runtime: normalised error of older chunks against the picture seen now (used by rereach.RereachArms)."""

    def __init__(self, path, device):
        self.jepa = Jepa(path, device)
        if self.jepa.calibration is None:
            raise ValueError(f'{path}: not calibrated (src/train_jepa_reach.py calibrate)')
        self.reset()

    def reset(self):
        self.seen = {}      # step -> (feature, measured joints)

    def observe(self, t, rgb, state):
        self.seen = {s: v for s, v in self.seen.items() if t - s <= self.jepa.predictor.horizon}
        if rgb is None:
            return
        image = np.asarray(rgb)
        if image.shape[:2] != (240, 320):
            image = np.asarray(Image.fromarray(image).resize((320, 240), Image.BILINEAR))
        self.seen[t] = self.jepa.encode(image[None])[0], np.array(state[:JOINTS], dtype=np.float64)

    def errors(self, t, side, candidates):
        """-> normalised error >= 0 (nan where a picture is missing) and which candidates to reject for good"""
        errors, reject = np.full(len(candidates), np.nan), np.zeros(len(candidates), bool)
        use = [i for i, (s, _) in enumerate(candidates) if t in self.seen and s in self.seen
               and 1 <= t - s <= self.jepa.predictor.horizon]
        if not use:
            return errors, reject
        starts = [self.seen[candidates[i][0]] for i in use]
        plans = [np.asarray(candidates[i][1])[:t - candidates[i][0], :JOINTS] for i in use]
        predicted = self.jepa.predict(torch.stack([f for f, _ in starts]), np.stack([q for _, q in starts]), plans)
        raw = self.jepa.error(predicted, self.seen[t][0][None], np.repeat(self.seen[t][1][None], len(use), 0), side).cpu().numpy()
        h = np.array([len(p) for p in plans])
        errors[use], reject[use] = normalise(raw, h, side, self.jepa.calibration)
        return errors, reject


def normalise(raw, steps, side, calibration):
    """Error above the median of the successful demos at the same horizon, in units of (90 % - 50 %); beyond 99 %: reject"""
    c = calibration[side]
    middle, high, limit = (np.asarray(c[k])[np.asarray(steps) - 1] for k in ('q50', 'q90', 'q99'))
    return np.maximum(0, (raw - middle) / (high - middle)), raw > limit
