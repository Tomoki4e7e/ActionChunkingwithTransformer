#!/usr/bin/env python3
"""ROS1 XELA inference with live SAM 2 sock and foot masks from the right camera."""
import csv
from datetime import datetime
from functools import partial
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

import rt_control_ACT_xela as xela


MASK_MODES = ('sock_only', 'sock_foot', 'sock_foot_luma')
OBJECT_IDS = {'sock': 1, 'foot': 2}
INPUT_SIZE = (320, 240)


class MaskChunkPolicy(xela.ChunkPolicy):
    image_modes = MASK_MODES


class TrackingLost(RuntimeError):
    """The required object masks are unusable for this observation."""


def build_predictor(args, device):
    root = args.sam2_root.resolve()
    checkpoint = args.sam2_checkpoint or root / 'checkpoints/sam2_hiera_small.pt'
    if not (root / 'sam2/build_sam.py').is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f'Check --sam2-root ({root}) and --sam2-checkpoint ({checkpoint})')
    # The ShareSet camera predictor also imports convert_mask_to_image by its bare name.
    sys.path[:0] = [str(root), str(root / 'sam2')]
    from sam2.build_sam import build_sam2_camera_predictor

    if not torch.cuda.is_available():
        raise RuntimeError('The ShareSet SAM 2 camera tracker requires CUDA for video memory')
    torch.cuda.set_device(device)  # The camera predictor allocates on the current CUDA device.
    return build_sam2_camera_predictor(args.sam2_config, str(checkpoint), device=device)


def select_points(bgr, name, shutting_down):
    """Collect positive and negative prompts on one frozen camera frame."""
    import cv2

    points, labels = [], []
    window = f'{name}: left=include, right=exclude, Enter=accept, Esc=quit'

    def click(event, x, y, flags, userdata):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            points.append((x, y))
            labels.append(int(event == cv2.EVENT_LBUTTONDOWN))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(window, click)
        while not shutting_down():
            view = bgr.copy()
            for point, label in zip(points, labels):
                cv2.circle(view, point, 5, (0, 255, 0) if label else (0, 0, 255), -1)
            cv2.imshow(window, view)
            key = cv2.waitKey(40) & 255
            if key in (10, 13) and 1 in labels:
                return points, labels
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        raise InterruptedError('SAM 2 prompt selection cancelled')
    finally:
        cv2.destroyWindow(window)


def compose_image(rgb, masks, mode):
    """Use the notebook's channel order, 0/255 mask encoding and resampling."""
    if mode not in MASK_MODES:
        raise ValueError(f'Unsupported image mode: {mode}')
    width, height = INPUT_SIZE
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    objects = ('sock',) if mode == 'sock_only' else ('sock', 'foot')
    for channel, name in enumerate(objects):
        mask = masks.get(name)
        if mask is None or mask.shape != rgb.shape[:2]:
            raise TrackingLost(f'Missing or misaligned {name} mask')
        pixels[..., channel] = Image.fromarray(mask).resize(INPUT_SIZE, Image.Resampling.NEAREST)
        if not pixels[..., channel].any():
            raise TrackingLost(f'Empty {name} mask at ACT resolution')
    if mode == 'sock_foot_luma':
        pixels[..., 2] = Image.fromarray(rgb).convert('L').resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    return pixels


class MaskTracker:
    def __init__(self, predictor, mode, prompt, threshold):
        self.predictor = predictor
        self.mode = mode
        self.names = ('sock',) if mode == 'sock_only' else ('sock', 'foot')
        self.prompt = prompt
        self.threshold = threshold
        self.shape = None

    @torch.inference_mode()
    def process(self, rgb):
        # The dataset mask generator supplies OpenCV BGR arrays to this predictor.
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast('cuda', dtype=dtype, enabled=torch.cuda.is_available()):
            ids, logits = self.predict(bgr)
        if logits.shape != (len(ids), 1, *rgb.shape[:2]) or not torch.isfinite(logits).all():
            raise TrackingLost('Invalid SAM 2 mask scores')
        masks = (logits[:, 0] > self.threshold).to(torch.uint8).mul_(255).cpu().numpy()
        by_id = dict(zip(ids, masks))
        return compose_image(rgb, {name: by_id.get(OBJECT_IDS[name]) for name in self.names}, self.mode)

    def predict(self, bgr):
        if self.shape is None:
            self.predictor.load_first_frame(bgr)
            for name in self.names:
                points, labels = self.prompt(bgr, name)
                points = np.asarray(points, dtype=np.float32)
                if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
                        or not ((points >= 0) & (points < (bgr.shape[1], bgr.shape[0]))).all()):
                    raise ValueError(f'Invalid {name} prompt for camera size {bgr.shape[1]} x {bgr.shape[0]}')
                _, ids, logits = self.predictor.add_new_points(
                    frame_idx=0, obj_id=OBJECT_IDS[name], points=points, labels=np.asarray(labels, np.int32))
            self.shape = bgr.shape
            return ids, logits
        if bgr.shape != self.shape:
            raise TrackingLost(f'Camera shape changed from {self.shape} to {bgr.shape}')
        return self.predictor.track(bgr)


def run_steps(rospy, args, policy, obs, commands, *, tracker):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        (args.output / 'inputs').mkdir(exist_ok=True)
    rate = rospy.Rate(args.control_freq)
    filters = xela.StateFilter()
    step, last_stamp = 0, None
    rospy.loginfo(f'ACT {policy.image_mode}, SAM 2 on right camera; output: {args.output}')
    with (args.output / 'inference.csv').open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['step', 'image_monotonic_s', 'segmentation_ms', 'image_age_ms',
                         'chunk_offset', 'published'] + [f'observed_{i}' for i in range(216)]
                        + [f'predicted_{i}' for i in range(216)] + list(xela.JOINT_NAMES))
        while not rospy.is_shutdown() and step < args.steps:
            now = time.monotonic()
            frame, waiting = obs.snapshot(now, args.max_age, last_stamp)
            if frame is None:
                if waiting != 'no new right camera frame' or (last_stamp is not None and now - last_stamp > args.max_age):
                    policy.reset()
                    filters = xela.StateFilter()
                rospy.logwarn_throttle(5, f'Waiting for fresh observations: {waiting}')
                rate.sleep()
                continue
            stamp, oldest, rgb, angles, torque, touch = frame
            if last_stamp is not None and stamp <= last_stamp:
                rate.sleep()
                continue
            if last_stamp is not None and stamp - last_stamp > args.max_age:
                policy.reset()
                filters = xela.StateFilter()
            last_stamp = stamp
            begin = time.monotonic()
            try:
                pixels = tracker.process(rgb)
            except TrackingLost as error:
                policy.reset()
                raise TrackingLost(f'{error}. Restart with new sock/foot prompts.') from error
            segmented = time.monotonic()
            if segmented - oldest > args.max_age:
                # A human may have spent several seconds prompting the first image.
                policy.reset()
                filters = xela.StateFilter()
                rospy.logwarn_throttle(2, 'Mask or robot observation expired during segmentation')
            else:
                state = filters.observe(angles, torque, touch)
                if state is not None:
                    offset, prediction = policy.step(pixels, state)
                    ready = time.monotonic()
                    if ready - oldest > args.max_age:
                        policy.reset()
                        filters = xela.StateFilter()
                        rospy.logwarn_throttle(2, 'Observation expired during ACT inference')
                    else:
                        target = commands.send(prediction[:18]) if commands is not None else [None] * 18
                        writer.writerow([step, stamp, (segmented - begin) * 1000, (ready - stamp) * 1000,
                                         offset, commands is not None, *state, *prediction, *target])
                        file.flush()
                        if args.save_inputs:
                            Image.fromarray(pixels).save(args.output / 'inputs' / f'{step:06d}.png')
                        step += 1
            rate.sleep()


def run(args):
    import rospy

    rospy.init_node('rt_control_act_xela_mask', anonymous=True)
    device = 'cpu' if args.device < 0 else f'cuda:{args.device}'
    policy = MaskChunkPolicy(args.ckpt_path, device, args.adoption_length, args.temporal_agg,
                             args.temporal_agg_weight, args.temporal_agg_steps)
    if args.image_mode and args.image_mode != policy.image_mode:
        raise ValueError(f'--image_mode {args.image_mode} conflicts with checkpoint {policy.image_mode}')

    def prompt(bgr, name):
        points = args.sock_point if name == 'sock' else args.foot_point
        if points:
            return points, [1] * len(points)
        return select_points(bgr, name, rospy.is_shutdown)

    sam_device = f'cuda:{max(0, args.device)}'
    tracker = MaskTracker(build_predictor(args, sam_device), policy.image_mode, prompt, args.mask_threshold)
    xela.run_controller(rospy, args, policy, partial(run_steps, tracker=tracker))


def parse_args(argv=None):
    parser = xela.controller_parser(__doc__)
    parser.set_defaults(adoption_length=5, output=Path('output/online') /
                        datetime.now().strftime('act_xela_mask_%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--image_mode', choices=MASK_MODES, help='Expected checkpoint mode (default: read config.yaml)')
    parser.add_argument('--sam2-root', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'ShareSet/sam2_realtime',
                        help='ShareSet sam2_realtime source directory')
    parser.add_argument('--sam2-config', default='sam2_hiera_s.yaml')
    parser.add_argument('--sam2-checkpoint', type=Path, help='Default: <sam2-root>/checkpoints/sam2_hiera_small.pt')
    parser.add_argument('--mask-threshold', type=float, default=0.2, help='SAM 2 mask logit threshold')
    for name in OBJECT_IDS:
        parser.add_argument(f'--{name}-point', nargs=2, action='append', type=int, metavar=('X', 'Y'),
                            help=f'Positive {name} point in original camera pixels (repeatable; default: click)')
    parser.add_argument('--save-inputs', action='store_true', help='Save 320x240 composite PNGs alongside the CSV')
    args = xela.parse_args(argv, parser=parser)
    if not np.isfinite(args.mask_threshold):
        parser.error('--mask-threshold must be finite')
    return args


if __name__ == '__main__':
    run(parse_args())
