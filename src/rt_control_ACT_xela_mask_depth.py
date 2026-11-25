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


DEPTH_MODE = 'sock_foot_depth_luma'
PROJECT = Path(__file__).resolve().parents[1]


class DepthMaskChunkPolicy(mask.MaskChunkPolicy):
    image_modes = (*mask.MASK_MODES, DEPTH_MODE)


class DepthInput:
    def __init__(self, model, low, high):
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError(f'Invalid training depth range [{low}, {high}]')
        self.model = model
        self.low = low
        self.high = high

    @torch.inference_mode()
    def __call__(self, rgb, mask_luma):
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        depth = self.model.infer_image(bgr, input_size=518)
        if depth.shape != rgb.shape[:2] or not np.isfinite(depth).all():
            raise ValueError('Depth Anything V2 returned an invalid depth map for the right camera')
        scaled = np.clip((depth - self.low) / (self.high - self.low), 0, 1)
        depth8 = Image.fromarray((scaled * 255).astype(np.uint8))
        # Nearest-neighbor sampling selects the same source pixel for depth and each mask.
        sampled = np.asarray(depth8.resize(mask.INPUT_SIZE, Image.Resampling.NEAREST))
        pixels = mask_luma.copy()
        pixels[..., :2] = np.where(mask_luma[..., :2] != 0, sampled[..., None], 0)
        return pixels


def build_depth_input(args):
    root = args.depth_root.resolve()
    checkpoint = args.depth_checkpoint or root / 'checkpoints/depth_anything_v2_vits.pth'
    if not (root / 'depth_anything_v2/dpt.py').is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f'Check --depth-root ({root}) and --depth-checkpoint ({checkpoint})')
    with args.depth_range.open() as file:
        bounds = json.load(file)
    sys.path.insert(0, str(root))
    from depth_anything_v2.dpt import DepthAnythingV2

    # ShareSet's image2tensor puts its input on the current CUDA device selected by SAM 2.
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return DepthInput(model.to(f'cuda:{max(0, args.device)}').eval(),
                      float(bounds['depth_min']), float(bounds['depth_max']))


def run(args):
    import rospy

    rospy.init_node('rt_control_act_xela_mask_depth', anonymous=True)
    policy = mask.load_policy(args, DepthMaskChunkPolicy)
    use_depth = policy.image_mode == DEPTH_MODE
    tracker_mode = 'sock_foot_luma' if use_depth else policy.image_mode
    tracker = mask.build_tracker(args, tracker_mode, rospy.is_shutdown)
    depth_input = build_depth_input(args) if use_depth else None
    if use_depth:
        rospy.loginfo(f'Using training depth range [{depth_input.low}, {depth_input.high}] from {args.depth_range}')
    step_loop = partial(mask.run_steps, tracker=tracker, depth_input=depth_input)
    xela.run_controller(rospy, args, policy, step_loop)


def parse_args(argv=None):
    parser = mask.mask_parser(__doc__, DepthMaskChunkPolicy.image_modes)
    parser.set_defaults(output=Path('output/online') /
                        datetime.now().strftime('act_xela_mask_depth_%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--depth-root', type=Path, default=PROJECT.parents[1] / 'ShareSet/Depth-Anything-V2')
    parser.add_argument('--depth-checkpoint', type=Path, help='Default: <depth-root>/checkpoints/depth_anything_v2_vits.pth')
    parser.add_argument('--depth-range', type=Path,
                        default=PROJECT / 'dataset/raw_data/sock_regrasping_dataset_v1/train/depth.json',
                        help='Training depth_min and depth_max JSON for this checkpoint')
    return mask.parse_args(argv, parser=parser)


if __name__ == '__main__':
    run(parse_args())
