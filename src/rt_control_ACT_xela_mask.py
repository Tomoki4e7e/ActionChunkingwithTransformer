#!/usr/bin/env python3
"""ROS1 XELA inference with live SAM 2 sock and foot masks from the right camera."""
import csv
from collections import deque
from datetime import datetime
from functools import partial
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch

import rt_control_ACT_xela as xela
from image_input import UNION_DEPTH_RGB


MASK_MODES = ('sock_only', 'sock_foot', 'sock_foot_luma')
OBJECT_IDS = {'sock': 1, 'foot': 2}
UNION_IDS = {**OBJECT_IDS, 'left_arm': 3, 'left_gripper': 4, 'right_arm': 5, 'right_gripper': 6}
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
    """Align each required mask, returning either image channels or the depth foreground."""
    if mode not in (*MASK_MODES, UNION_DEPTH_RGB):
        raise ValueError(f'Unsupported image mode: {mode}')
    width, height = INPUT_SIZE
    objects = UNION_IDS if mode == UNION_DEPTH_RGB else OBJECT_IDS
    if mode == 'sock_only':
        objects = ('sock',)
    resized = []
    for name in objects:
        mask = masks.get(name)
        if mask is None or mask.shape != rgb.shape[:2]:
            raise TrackingLost(f'Missing or misaligned {name} mask')
        small = np.asarray(Image.fromarray(mask).resize(INPUT_SIZE, Image.Resampling.NEAREST))
        if not small.any():
            raise TrackingLost(f'Empty {name} mask at ACT resolution')
        resized.append(small)
    if mode == UNION_DEPTH_RGB:
        return np.logical_or.reduce(resized)
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[..., :len(resized)] = np.stack(resized, axis=-1)
    if mode == 'sock_foot_luma':
        pixels[..., 2] = Image.fromarray(rgb).convert('L').resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    return pixels


class MaskTracker:
    def __init__(self, predictor, mode, prompt, threshold):
        self.predictor = predictor
        self.mode = mode
        self.ids = UNION_IDS if mode == UNION_DEPTH_RGB else OBJECT_IDS
        self.names = ('sock',) if mode == 'sock_only' else tuple(self.ids)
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
        return compose_image(rgb, {name: by_id.get(self.ids[name]) for name in self.names}, self.mode)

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
                    frame_idx=0, obj_id=self.ids[name], points=points, labels=np.asarray(labels, np.int32))
            self.shape = bgr.shape
            return ids, logits
        if bgr.shape != self.shape:
            raise TrackingLost(f'Camera shape changed from {self.shape} to {bgr.shape}')
        return self.predictor.track(bgr)


class _PreparedChunk:
    def __init__(self, actions, pixels, segmentation_ms, depth_ms, stamp, ready, seconds):
        self.actions = actions
        self.pixels = pixels
        self.segmentation_ms = segmentation_ms
        self.depth_ms = depth_ms
        self.stamp = stamp
        self.ready = ready
        self.seconds = seconds


class ChunkPrefetch:
    """Prepare the next ACT chunk while the current actions are published."""

    def __init__(self, policy, tracker, depth_input, args):
        self.policy = policy
        self.tracker = tracker
        self.depth_input = depth_input
        self.args = args
        self.lock = threading.Lock()
        self.thread = None
        self.generation = 0
        self.staged = None
        self.lost = None
        self.error = None
        self.expired = None
        self.lead = 1
        self.meta = None
        self.meta_fresh = False

    def invalidate(self):
        with self.lock:
            self.generation += 1
            self.staged = None
            self.expired = None
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def close(self):
        self.invalidate()
        self._raise_if_failed()

    def infer(self, rgb, state, oldest, stamp, timestep):
        try:
            prepared, expired = self._compute(rgb, state, oldest, stamp, self.generation, timestep)
        except TrackingLost:
            self.policy.reset()
            raise
        if prepared is None:
            return None, expired
        self._remember(prepared)
        return prepared, None

    def start(self, rgb, state, oldest, stamp, timestep):
        generation = self.generation
        self.thread = threading.Thread(
            target=self._background,
            args=(np.ascontiguousarray(rgb), np.array(state, copy=True), oldest, stamp, generation, timestep),
            daemon=True)
        self.thread.start()

    def poll(self, block):
        thread = self.thread
        if thread is not None:
            if thread.is_alive() and not block:
                return False
            thread.join()
            self.thread = None
        self._raise_if_failed()
        return self.staged is not None

    def take_staged(self):
        with self.lock:
            prepared = self.staged
            self.staged = None
            expired = self.expired
            self.expired = None
        if prepared is not None:
            self._remember(prepared)
        return prepared, expired

    def should_prefetch(self, step):
        pending = len(self.policy.pending)
        if self.thread is not None or self.staged is not None or pending <= 0:
            return False
        if step + pending >= self.args.steps:
            return False
        return pending <= self.lead

    def install(self, prepared):
        self.policy.pending.extend(prepared.actions)
        self.meta = prepared
        self.meta_fresh = True

    def pop(self):
        offset = self.policy.length - len(self.policy.pending)
        action = self.policy.pending.popleft()
        meta = self.meta if self.meta_fresh else None
        self.meta_fresh = False
        return action, offset, meta

    def _remember(self, prepared):
        self.lead = max(1, math.ceil(prepared.seconds * self.args.control_freq) + 1)

    def _raise_if_failed(self):
        with self.lock:
            lost, error = self.lost, self.error
            self.lost = self.error = None
        if lost is not None:
            self.policy.reset()
            raise lost
        if error is not None:
            raise error

    def _background(self, rgb, state, oldest, stamp, generation, timestep):
        try:
            if self.args.device > 0:
                # The SAM and depth backends allocate on the thread's current CUDA device.
                torch.cuda.set_device(self.args.device)
            prepared, expired = self._compute(rgb, state, oldest, stamp, generation, timestep)
        except TrackingLost as error:
            with self.lock:
                self.lost = error
            return
        except Exception as error:
            with self.lock:
                self.error = error
            return
        with self.lock:
            if generation != self.generation:
                return
            self.staged = prepared
            self.expired = expired

    def _compute(self, rgb, state, oldest, stamp, generation, timestep):
        begin = time.monotonic()
        kind, segmentation_ms, pixels, depth_ms = _query_vision(
            self.tracker, self.depth_input, self.args, rgb, oldest)
        if generation != self.generation:
            return None, None
        if kind != 'ok':
            return None, kind
        actions = self.policy.adopted_actions(pixels, state, timestep)
        ready = time.monotonic()
        if generation != self.generation:
            return None, None
        if ready - oldest > self.args.max_age:
            return None, 'act'
        return _PreparedChunk(actions, pixels, segmentation_ms, depth_ms, stamp, ready,
                              ready - begin), None


def _query_vision(tracker, depth_input, args, rgb, oldest):
    begin = time.monotonic()
    try:
        pixels = tracker.process(rgb)
    except TrackingLost as error:
        raise TrackingLost(f'{error}. Restart with new object prompts.') from error
    segmented = time.monotonic()
    segmentation_ms = (segmented - begin) * 1000
    if segmented - oldest > args.max_age:
        return 'segmentation', segmentation_ms, None, 0.
    depth_ms = 0.
    if depth_input is not None:
        started = time.monotonic()
        pixels = depth_input(rgb, pixels)
        finished = time.monotonic()
        depth_ms = (finished - started) * 1000
        if finished - oldest > args.max_age:
            return 'depth', segmentation_ms, None, depth_ms
    return 'ok', segmentation_ms, pixels, depth_ms


def _expiry_message(kind):
    if kind == 'depth':
        return 'Observation expired during depth inference'
    if kind == 'act':
        return 'Observation expired during ACT inference'
    return 'Mask or robot observation expired during segmentation'


def run_steps(rospy, args, policy, obs, commands, *, tracker, depth_input=None):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        (args.output / 'inputs').mkdir(exist_ok=True)
    rate = rospy.Rate(args.control_freq)
    filters = xela.StateFilter()
    step, last_stamp = 0, None
    adaptive = getattr(getattr(policy, 'aac', None), 'mode', None) == 'adaptive'
    queued = (not adaptive and getattr(policy, 'temporal_agg', False) is not True
              and isinstance(getattr(policy, 'pending', None), deque))
    prefetch = ChunkPrefetch(policy, tracker, depth_input, args) if queued else None
    rospy.loginfo(f'ACT {policy.image_mode}, SAM 2 when refreshing a chunk, '
                  f'actions at {args.control_freq:g} Hz; output: {args.output}')

    def reset_stream():
        nonlocal filters
        policy.reset()
        filters = xela.StateFilter()
        if prefetch is not None:
            prefetch.invalidate()

    def publish(prediction, offset, image_stamp, age_ms, segmentation_ms, depth_stats, pixels, state):
        nonlocal step
        target = commands.send(prediction[:18]) if commands is not None else [None] * 18
        writer.writerow([step, image_stamp, segmentation_ms, *depth_stats, age_ms, offset,
                         commands is not None, *state, *prediction, *target])
        file.flush()
        if args.save_inputs and pixels is not None:
            Image.fromarray(pixels).save(args.output / 'inputs' / f'{step:06d}.png')
        step += 1
        rate.sleep()

    def legacy_tick(rgb, oldest, stamp, angles, torque, touch):
        # Monotonic calls stay begin, segmented, optional depth pair, then ready.
        try:
            kind, segmentation_ms, pixels, depth_ms = _query_vision(
                tracker, depth_input, args, rgb, oldest)
        except TrackingLost:
            policy.reset()
            raise
        if kind != 'ok':
            reset_stream()
            rospy.logwarn_throttle(2, _expiry_message(kind))
            rate.sleep()
            return
        state = filters.observe(angles, torque, touch)
        if state is None:
            rate.sleep()
            return
        query = True
        if depth_input is not None:
            query = bool(policy.needs_query())
            if not query:
                pixels = None
                depth_ms = 0.
        depth_stats = [query, depth_ms] if depth_input is not None else []
        offset, prediction = policy.step(pixels, state, step)
        ready = time.monotonic()
        if ready - oldest > args.max_age:
            reset_stream()
            rospy.logwarn_throttle(2, 'Observation expired during ACT inference')
            rate.sleep()
            return
        publish(prediction, offset, stamp, (ready - stamp) * 1000, segmentation_ms, depth_stats,
                pixels if query else None, state)

    def query_tick(rgb, oldest, stamp, angles, torque, touch):
        state = filters.observe(angles, torque, touch)
        if state is None:
            rate.sleep()
            return
        query = policy.needs_query()
        segmentation_ms, depth_ms, pixels = 0., 0., None
        if query:
            try:
                kind, segmentation_ms, pixels, depth_ms = _query_vision(
                    tracker, depth_input, args, rgb, oldest)
            except TrackingLost:
                policy.reset()
                raise
            if kind != 'ok':
                reset_stream()
                rospy.logwarn_throttle(2, _expiry_message(kind))
                rate.sleep()
                return
        depth_stats = [query, depth_ms] if depth_input is not None else []
        offset, prediction = policy.step(pixels, state, step)
        ready = time.monotonic()
        if ready - oldest > args.max_age:
            reset_stream()
            rospy.logwarn_throttle(2, 'Observation expired during ACT inference')
            rate.sleep()
            return
        publish(prediction, offset, stamp, (ready - stamp) * 1000, segmentation_ms, depth_stats,
                pixels, state)

    def chunk_tick(rgb, oldest, stamp, angles, torque, touch):
        state = filters.observe(angles, torque, touch)
        if state is None:
            rate.sleep()
            return
        prefetch.poll(block=not policy.pending)
        if prefetch.staged is None and prefetch.expired is not None:
            _, expired = prefetch.take_staged()
            if expired and policy.pending:
                rospy.logwarn(f'{_expiry_message(expired)}; continuing the current actions')
            elif expired:
                rospy.logwarn_throttle(2, _expiry_message(expired))
        if not policy.pending and prefetch.staged is not None:
            prepared, _ = prefetch.take_staged()
            prefetch.install(prepared)
        if not policy.pending:
            try:
                prepared, expired = prefetch.infer(rgb, state, oldest, stamp, step)
            except TrackingLost:
                raise
            if prepared is None:
                reset_stream()
                rospy.logwarn_throttle(2, _expiry_message(expired))
                rate.sleep()
                return
            prefetch.install(prepared)
        if prefetch.should_prefetch(step):
            prefetch.start(rgb, state, oldest, stamp, step)
        prediction, offset, meta = prefetch.pop()
        if meta is None:
            depth_stats = [False, 0.] if depth_input is not None else []
            publish(prediction, offset, stamp, (time.monotonic() - stamp) * 1000, 0., depth_stats, None, state)
            return
        depth_stats = [True, meta.depth_ms] if depth_input is not None else []
        publish(prediction, offset, meta.stamp, (meta.ready - meta.stamp) * 1000, meta.segmentation_ms,
                depth_stats, meta.pixels, state)

    try:
        with (args.output / 'inference.csv').open('x', newline='') as file:
            writer = csv.writer(file)
            depth_columns = ['act_query', 'depth_ms'] if depth_input is not None else []
            writer.writerow(['step', 'image_monotonic_s', 'segmentation_ms', *depth_columns, 'image_age_ms',
                             'chunk_offset', 'published'] + [f'observed_{i}' for i in range(216)]
                            + [f'predicted_{i}' for i in range(216)] + list(xela.JOINT_NAMES))
            while not rospy.is_shutdown() and step < args.steps:
                now = time.monotonic()
                frame, waiting = obs.snapshot(now, args.max_age, last_stamp)
                if frame is None:
                    if (waiting != 'no new right camera frame'
                            or (last_stamp is not None and now - last_stamp > args.max_age)):
                        reset_stream()
                    rospy.logwarn_throttle(5, f'Waiting for fresh observations: {waiting}')
                    rate.sleep()
                    continue
                stamp, oldest, rgb, angles, torque, touch = frame
                if last_stamp is not None and stamp <= last_stamp:
                    rate.sleep()
                    continue
                if last_stamp is not None and stamp - last_stamp > args.max_age:
                    reset_stream()
                last_stamp = stamp
                if prefetch is not None:
                    chunk_tick(rgb, oldest, stamp, angles, torque, touch)
                elif adaptive or getattr(policy, 'temporal_agg', False) is True:
                    query_tick(rgb, oldest, stamp, angles, torque, touch)
                else:
                    legacy_tick(rgb, oldest, stamp, angles, torque, touch)
    finally:
        if prefetch is not None:
            prefetch.close()


def build_tracker(args, mode, shutting_down):
    def prompt(bgr, name):
        points = getattr(args, f'{name}_point')
        if points:
            return points, [1] * len(points)
        return select_points(bgr, name, shutting_down)

    sam_device = f'cuda:{max(0, args.device)}'
    return MaskTracker(build_predictor(args, sam_device), mode, prompt, args.mask_threshold)


def load_policy(args, policy_class):
    device = 'cpu' if args.device < 0 else f'cuda:{args.device}'
    policy = policy_class(args.ckpt_path, device, args.adoption_length, args.temporal_agg,
                          args.temporal_agg_weight, args.temporal_agg_steps)
    if args.image_mode and args.image_mode != policy.image_mode:
        raise ValueError(f'--image_mode {args.image_mode} conflicts with checkpoint {policy.image_mode}')
    return policy


def run(args):
    import rospy

    rospy.init_node('rt_control_act_xela_mask', anonymous=True)
    policy = load_policy(args, MaskChunkPolicy)
    tracker = build_tracker(args, policy.image_mode, rospy.is_shutdown)
    xela.run_controller(rospy, args, policy, partial(run_steps, tracker=tracker))


def mask_parser(description=__doc__, modes=MASK_MODES):
    parser = xela.controller_parser(description)
    parser.set_defaults(adoption_length=5, output=Path('output/online') /
                        datetime.now().strftime('act_xela_mask_%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--image_mode', choices=modes, help='Expected checkpoint mode (default: read config.yaml)')
    parser.add_argument('--sam2-root', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'ShareSet/sam2_realtime',
                        help='ShareSet sam2_realtime source directory')
    parser.add_argument('--sam2-config', default='sam2_hiera_s.yaml')
    parser.add_argument('--sam2-checkpoint', type=Path, help='Default: <sam2-root>/checkpoints/sam2_hiera_small.pt')
    parser.add_argument('--mask-threshold', type=float, default=0.2, help='SAM 2 mask logit threshold')
    for name in (UNION_IDS if UNION_DEPTH_RGB in modes else OBJECT_IDS):
        parser.add_argument(f'--{name.replace("_", "-")}-point', nargs=2, action='append', type=int, metavar=('X', 'Y'),
                            help=f'Positive {name} point in original camera pixels (repeatable; default: click)')
    return parser


def parse_args(argv=None, *, parser=None):
    if parser is None:
        parser = mask_parser()
    args = xela.parse_args(argv, parser=parser)
    if not np.isfinite(args.mask_threshold):
        parser.error('--mask-threshold must be finite')
    return args


if __name__ == '__main__':
    run(parse_args())
