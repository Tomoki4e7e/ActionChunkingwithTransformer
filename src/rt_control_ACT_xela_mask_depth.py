#!/usr/bin/env python3
"""ROS1 XELA inference with SAM 2 masks and optional Depth Anything V2 relative depth."""
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

import rt_control_ACT_xela as xela
import rt_control_ACT_xela_mask as mask
from image_input import UNION_DEPTH_RGB


DEPTH_MODE = 'sock_foot_depth_luma'
PROJECT = Path(__file__).resolve().parents[1]


class DepthMaskChunkPolicy(mask.MaskChunkPolicy):
    image_modes = (*mask.MASK_MODES, DEPTH_MODE, UNION_DEPTH_RGB)


class DepthInput:
    def __init__(self, model, low, high, mode=DEPTH_MODE):
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError(f'Invalid training depth range [{low}, {high}]')
        self.model = model
        self.low = low
        self.high = high
        self.mode = mode

    @torch.inference_mode()
    def __call__(self, rgb, tracked):
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        depth = self.model.infer_image(bgr, input_size=518)
        if depth.shape != rgb.shape[:2] or not np.isfinite(depth).all():
            raise ValueError('Depth Anything V2 returned an invalid depth map for the right camera')
        scaled = np.clip((depth - self.low) / (self.high - self.low), 0, 1)
        depth8 = Image.fromarray((scaled * 255).astype(np.uint8))
        # Nearest-neighbor sampling selects the same source pixel for depth and each mask.
        sampled = np.asarray(depth8.resize(mask.INPUT_SIZE, Image.Resampling.NEAREST))
        if self.mode == UNION_DEPTH_RGB:
            if tracked.dtype != bool or tracked.shape != sampled.shape:
                raise ValueError('Expected a foreground union mask at ACT resolution')
            background = np.asarray(Image.fromarray(rgb).resize(mask.INPUT_SIZE, Image.Resampling.BILINEAR))
            return np.where(tracked[..., None], sampled[..., None], background)
        pixels = tracked.copy()
        pixels[..., :2] = np.where(tracked[..., :2] != 0, sampled[..., None], 0)
        return pixels


def build_depth_input(args, mode=DEPTH_MODE):
    root = args.depth_root.resolve()
    checkpoint = args.depth_checkpoint or root / 'checkpoints/depth_anything_v2_vits.pth'
    if not (root / 'depth_anything_v2/dpt.py').is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f'Check --depth-root ({root}) and --depth-checkpoint ({checkpoint})')
    range_file = args.depth_range
    if range_file is None:
        range_file = (args.ckpt_path.with_name('depth.json') if mode == UNION_DEPTH_RGB else
                      PROJECT / 'dataset/raw_data/sock_regrasping_dataset_v1/train/depth.json')
    with range_file.open() as file:
        bounds = json.load(file)
    sys.path.insert(0, str(root))
    from depth_anything_v2.dpt import DepthAnythingV2

    # ShareSet's image2tensor puts its input on the current CUDA device selected by SAM 2.
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return DepthInput(model.to(f'cuda:{max(0, args.device)}').eval(),
                      float(bounds['depth_min']), float(bounds['depth_max']), mode)


def run(args):
    import rospy

    rospy.init_node('rt_control_act_xela_mask_depth', anonymous=True)
    policy = mask.load_policy(args, DepthMaskChunkPolicy)
    use_depth = policy.image_mode in (DEPTH_MODE, UNION_DEPTH_RGB)
    tracker_mode = 'sock_foot_luma' if policy.image_mode == DEPTH_MODE else policy.image_mode
    tracker = mask.build_tracker(args, tracker_mode, rospy.is_shutdown)
    depth_input = build_depth_input(args, policy.image_mode) if use_depth else None
    if use_depth:
        rospy.loginfo(f'Using training depth range [{depth_input.low}, {depth_input.high}] for {policy.image_mode}')
    step_loop = partial(mask.run_steps, tracker=tracker, depth_input=depth_input)
    xela.run_controller(rospy, args, policy, step_loop)


def parse_args(argv=None):
    parser = mask.mask_parser(__doc__, DepthMaskChunkPolicy.image_modes)
    parser.set_defaults(output=Path('output/online') /
                        datetime.now().strftime('act_xela_mask_depth_%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--depth-root', type=Path, default=PROJECT.parents[1] / 'ShareSet/Depth-Anything-V2')
    parser.add_argument('--depth-checkpoint', type=Path, help='Default: <depth-root>/checkpoints/depth_anything_v2_vits.pth')
    parser.add_argument('--depth-range', type=Path,
                        help='Training depth range JSON (union_depth_rgb defaults to depth.json next to checkpoint)')
    return mask.parse_args(argv, parser=parser)


if __name__ == '__main__':
    run(parse_args())
