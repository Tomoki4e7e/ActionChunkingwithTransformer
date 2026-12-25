#!/usr/bin/env python3
"""ROS1 Torobo inference for the 216-channel sock ACT checkpoints."""
import argparse
import csv
import json
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.signal import savgol_coeffs

from policy import ACTPolicy
from tactile_empty_pattern import checkpoint_pattern
from aac_inference import AACInference, add_aac_options, resolve_aac


def install_modality_split(policy, folder):
    """Checkpoints trained by src/modality_split_act.py (⑬) carry modality_split.json: install the same split (the arm outputs
    do not see the touch). Other checkpoints are left exactly as they are. ⑫b (modality_weight_act.py) is not supported here."""
    if (folder / 'modality_weight.json').is_file():
        raise ValueError(f'{folder}: a ⑫b checkpoint (modality_weight.json); this controller does not support it')
    marker = folder / 'modality_split.json'
    if not marker.is_file():
        return None
    from modality_split_act import install
    split = json.loads(marker.read_text())['split']
    install(policy.model, split)
    print(f'modality split "{split}" installed from {marker}', flush=True)
    return split


JOINT_NAMES = (
    'left_arm/joint_1', 'left_arm/joint_2', 'left_arm/joint_3', 'left_arm/joint_4',
    'left_arm/joint_5', 'left_arm/joint_6', 'left_arm/joint_7',
    'left_gripper/finger_joint', 'left_gripper/mimic_joint',
    'right_arm/joint_1', 'right_arm/joint_2', 'right_arm/joint_3', 'right_arm/joint_4',
    'right_arm/joint_5', 'right_arm/joint_6', 'right_arm/joint_7',
    'right_gripper/finger_joint', 'right_gripper/mimic_joint',
)
# Controller split on the robot (StateViewer, ShareSet interplation_node.py): joints 1-5 of both arms are on the
# trajectory controller, joints 6 and 7 on the wrist impedance controller. Until 2026-12-15 joint_6 was sent to the
# trajectory controller, which does not own it, so it never moved in any real run before that date.
ARM_JOINT_NAMES = tuple(f'{side}_arm/joint_{i}' for side in ('left', 'right') for i in range(1, 6))
WRIST_JOINT_NAMES = tuple(f'{side}_arm/joint_{i}' for side in ('left', 'right') for i in (6, 7))


def _joint_indices(names):
    return tuple(JOINT_NAMES.index(name) for name in names)


COMMAND_GROUPS = {
    '/torobo/both_arms_online_joint_trajectory_controller/command': _joint_indices(ARM_JOINT_NAMES),
    '/torobo/both_wrists_online_joint_impedance_controller/command': _joint_indices(WRIST_JOINT_NAMES),
    '/torobo/left_gripper_controller/command': _joint_indices(
        ('left_gripper/finger_joint', 'left_gripper/mimic_joint')),
    '/torobo/right_gripper_controller/command': _joint_indices(
        ('right_gripper/finger_joint', 'right_gripper/mimic_joint')),
}
CAMERA_TOPIC = '/torobo/head/see3cam_right/camera/color/image_raw'
ROBOT_TOPIC = '/torobo/torobo_states'
# The robot state stream is about 1 kHz. Parsing every message holds the GIL and
# stretches a 10 ms ACT forward to several seconds, so keep 50 samples/s.
INPUT_SAMPLE_PERIOD = 0.02


def vector(values, width, label):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (width,) or not np.isfinite(values).all():
        raise ValueError(f'Expected {width} finite values for {label}, got {values.shape}')
    return values


def camera_rgb(msg):
    """Decode packed 8-bit camera rows, respecting sensor_msgs/Image.step padding."""
    encoding = msg.encoding.lower()
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(encoding)
    if channels is None:
        # Keep cv_bridge conversions available for other ROS camera formats.
        try:
            from cv_bridge import CvBridge
            return CvBridge().imgmsg_to_cv2(msg, 'rgb8')
        except ImportError as error:
            raise ValueError(f'Camera encoding {encoding} requires cv_bridge: {error}') from error

    row_bytes = msg.width * channels
    if msg.height <= 0 or msg.width <= 0 or msg.step < row_bytes:
        raise ValueError(f'Invalid {encoding} image dimensions or step')
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    pixels = rows[:, :row_bytes].reshape(msg.height, msg.width, channels)
    if encoding == 'mono8':
        return np.repeat(pixels, 3, axis=2)
    rgb = pixels[:, :, :3]
    if encoding in ('bgr8', 'bgra8'):
        rgb = rgb[:, :, ::-1]
    return np.ascontiguousarray(rgb)


class Observations:
    """Keep reception times per source, including each independent XELA socket."""
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {}

    def update(self, source, value, stamp):
        with self.lock:
            self.latest[source] = (stamp, value)

    def robot(self, msg, stamp):
        indices = {name: i for i, name in enumerate(msg.joint_names)}
        order = [indices[name] for name in JOINT_NAMES]
        angles = vector([msg.link_position[i] for i in order], 18, 'angles')
        torque = vector([msg.external_effort[i] for i in order], 18, 'external torque')
        self.update('robot', (angles, torque), stamp)

    def bus(self, bus, payload, stamp):
        packet = json.loads(payload)
        if isinstance(packet, dict) and '1' in packet:
            self.update(bus, vector(packet['1']['integer'], 90, bus), stamp)

    def tactile_topic(self, values, stamp):
        touch = vector(values, 180, 'XELA topic')
        with self.lock:
            self.latest['can0'] = (stamp, touch[:90])
            self.latest['can1'] = (stamp, touch[90:])

    def snapshot(self, now, max_age, last_image):
        with self.lock:
            waiting = []
            for key in ('image', 'robot', 'can0', 'can1'):
                if key not in self.latest:
                    waiting.append(f'{key} missing')
                else:
                    age = now - self.latest[key][0]
                    if age > max_age:
                        waiting.append(f'{key} stale ({age:.2f}s)')
            if waiting:
                return None, ', '.join(waiting)
            oldest = min(stamp for stamp, _ in self.latest.values())
            image_time, rgb = self.latest['image']
            if image_time == last_image:
                return None, 'no new right camera frame'
            angles, torque = self.latest['robot'][1]
            touch = np.concatenate((self.latest['can0'][1], self.latest['can1'][1]))
        return (image_time, oldest, rgb, angles, torque, touch), None


class StateFilter:
    """Quadratic endpoint estimates on the 10 Hz observation stream."""
    def __init__(self):
        self.torques = deque(maxlen=30)
        self.touches = deque(maxlen=15)
        self.torque_weights = savgol_coeffs(30, 2, pos=29, use='dot')
        self.touch_weights = savgol_coeffs(15, 2, pos=14, use='dot')

    def observe(self, angles, torque, touch):
        self.torques.append(torque)
        self.touches.append(touch)
        if len(self.torques) < self.torques.maxlen:
            return None
        return np.concatenate((angles, self.torque_weights @ np.asarray(self.torques),
                               self.touch_weights @ np.asarray(self.touches)))


RIGHT_J6 = JOINT_NAMES.index('right_arm/joint_6')
LEFT_WIDTH = JOINT_NAMES.index('left_gripper/finger_joint')
RIGHT_WIDTH = JOINT_NAMES.index('right_gripper/finger_joint')


class RightJ6Offset:
    """Add a fixed offset to the right joint_6 command until the right gripper has closed.

    Do not use this to compensate the joint_6 gap of the runs before 2026-12-15: that gap was the joint not being
    commanded at all (see ARM_JOINT_NAMES), not a lag. Measure the real tracking error first. The offset moves only
    the target; the stiffness is unchanged. It ramps in over `ramp` steps, and ramps out (for good) once the
    observed right width falls below `close_width` or the measured right joint_6 torque leaves
    [torque_low, torque_high] (outside the demonstrated free-space range: contact)."""

    def __init__(self, degrees, ramp=20, close_width=0.035, torque_low=0.0, torque_high=1.0):
        self.offset = np.deg2rad(degrees)
        self.step = 1 / max(int(ramp), 1)
        self.close_width = close_width
        self.torque_range = (torque_low, torque_high)
        self.level = 0.0
        self.released = None        # reason, once released

    @property
    def enabled(self):
        return self.offset != 0

    def update(self, angles, torque):
        """Advance one control step from the raw observation; return the offset (rad) to add now."""
        if not self.enabled:
            return 0.0
        if self.released is None:
            if angles[RIGHT_WIDTH] < self.close_width:
                self.released = f'right gripper closed (width {angles[RIGHT_WIDTH]:.4f})'
            elif not self.torque_range[0] <= torque[RIGHT_J6] <= self.torque_range[1]:
                self.released = f'right joint_6 torque {torque[RIGHT_J6]:.3f} outside {self.torque_range}'
        target = 0.0 if self.released else 1.0
        self.level = float(np.clip(target, self.level - self.step, self.level + self.step))
        return self.level * self.offset

    @staticmethod
    def apply(command, offset, lower=None, upper=None):
        """command (18,) with the offset on right joint_6, kept inside the joint limits when given."""
        command = np.array(command, dtype=np.float64, copy=True)
        if offset:
            value = command[RIGHT_J6] + offset
            if lower is not None:
                value = np.clip(value, min(lower[RIGHT_J6], command[RIGHT_J6]),
                                max(upper[RIGHT_J6], command[RIGHT_J6]))
            command[RIGHT_J6] = value
        return command


class BinaryGrippers:
    """Turn the ensembled gripper widths into a fully open / fully closed command, per gripper.

    Temporal ensembling averages chunks that close at slightly different times, so the width ramps down over about
    3 s (demos: 0.3 s) and the fingers reach the garment half closed (docs/real_robot_sceneshift.md §9). Here the
    gripper stays open until the predicted width falls below `close_below`, then closes; it reopens once the
    prediction rises above `open_above`. The command moves between the two ends over `steps` control steps."""

    def __init__(self, close_below=0.025, open_above=0.035, open_width=0.05, closed_width=0.0, steps=3):
        self.close_below, self.open_above = close_below, open_above
        self.open_width, self.closed_width = open_width, closed_width
        self.rate = (open_width - closed_width) / steps
        self.closed = {}            # joint index -> state; filled at the first step
        self.width = {}             # joint index -> last commanded width

    def apply(self, command, observed):
        """command (18,) with both finger widths replaced; also the [(gripper, closed)] switches of this step."""
        command = np.array(command, dtype=np.float64, copy=True)
        switched = []
        for side, i in (('left', LEFT_WIDTH), ('right', RIGHT_WIDTH)):
            if i not in self.closed:    # continue from where the gripper is
                self.width[i] = float(np.clip(observed[i], self.closed_width, self.open_width))
                self.closed[i] = self.width[i] < self.close_below
            before = self.closed[i]
            if command[i] < self.close_below:
                self.closed[i] = True
            elif command[i] > self.open_above:
                self.closed[i] = False
            if self.closed[i] != before:
                switched.append((side, self.closed[i]))
            target = self.closed_width if self.closed[i] else self.open_width
            self.width[i] = float(np.clip(target, self.width[i] - self.rate, self.width[i] + self.rate))
            command[i] = self.width[i]
        return command, switched


class RightMissReopen:
    """Force the right gripper open when it closed on nothing (docs/real_robot_sceneshift.md §12).

    A miss is the finger-on-finger taxel pattern: cosine to the recorded reference >= `cos` and norm > `min_norm`
    for `confirm` steps in a row with the observed width < `closed_width`, within `window` steps of the close (later
    matches are mostly garment slipping out during the dressing motion). The right width is then held open for at
    least `hold` steps and until the model itself asks for an open gripper, at most `max_hold` steps (by then every
    chunk predicted before the opening has left the ensemble). At most `max_retries` times per run. Without
    `return_arm` the arm joints are never changed: the model keeps moving both arms while the gripper is open.

    With `return_arm`, once the gripper is observed open the right arm retraces its own commands back to the one
    sent just before the close (last step with the observed width >= `open_above`) and waits there. On arrival
    apply() reports 'returned' and the caller must reset the policy, so that the plans made while it believed in the
    grasp are dropped. Where the command source changes (left arm at the reset, right arm at the hand-back) the
    command is blended from the last sent one over BLEND_STEPS. The left arm otherwise keeps following the model.

    With `return_left` as well, the left arm stops at the detection, retraces together with the right arm and waits
    at its own pose before the right close; the left gripper keeps its last command so that it does not drop the
    garment. Both arms and the left gripper go back to the model at the hand-back."""

    REFERENCE = Path(__file__).with_name('right_finger_contact.json')
    TOUCH = slice(36, 126)
    BASELINE_STEPS = 20
    BLEND_STEPS = 20
    ARMS = {'left': slice(0, 7), 'right': slice(9, 16)}

    def __init__(self, cos=0.9, confirm=5, window=20, hold=10, max_hold=50, max_retries=3, min_norm=3000.0,
                 closed_width=0.005, close_below=0.025, open_above=0.035, open_width=0.05, steps=3,
                 return_arm=False, return_left=False):
        self.return_arm = return_arm or return_left
        self.return_left = return_left
        self.moved = [JOINT_NAMES.index(f'{side}_arm/joint_{i}')       # joints that retrace
                      for side in (('left', 'right') if return_left else ('right',)) for i in range(1, 8)]
        self.left_width = None      # left gripper command kept while holding (return_left)
        self.path = []              # commands of those joints since the last step with the gripper open
        self.back = []              # commands still to retrace, next one last
        self.pose = None            # their command while holding
        self.returned = False
        self.after_reset = False
        self.sent = None            # last command (18,)
        self.blend = {}             # arm -> (command to blend from, remaining weight)
        self.reference = vector(json.loads(self.REFERENCE.read_text())['pattern'], 90, 'finger contact reference')
        self.reference = self.reference / np.linalg.norm(self.reference)
        self.cos, self.confirm, self.window = cos, confirm, window
        self.hold, self.max_hold, self.max_retries = hold, max_hold, max_retries
        self.min_norm, self.closed_width = min_norm, closed_width
        self.close_below, self.open_above, self.open_width = close_below, open_above, open_width
        self.rate = open_width / steps
        self.samples = []           # open-gripper tactile observations, until the baseline is complete
        self.baseline = None
        self.since_close = None     # steps since the observed width fell below close_below; None while open
        self.matches = 0
        self.held = None            # steps since the forced opening started; None when not holding
        self.width = None           # last width sent by this class; None when the command passes through
        self.retries = 0
        self.similarity = float('nan')

    def observe(self, state):
        """Update the miss detector; True when a miss is confirmed at this step."""
        width, touch = state[RIGHT_WIDTH], state[self.TOUCH]
        if width < self.close_below:
            self.since_close = 0 if self.since_close is None else self.since_close + 1
        else:
            self.since_close = None
        if self.baseline is None:
            if width > self.open_above:
                self.samples.append(np.array(touch))
                if len(self.samples) == self.BASELINE_STEPS:
                    self.baseline = np.mean(self.samples, axis=0)
            return False
        change = touch - self.baseline
        norm = np.linalg.norm(change)
        self.similarity = float(change @ self.reference / max(norm, 1e-9))
        match = (self.since_close is not None and self.since_close <= self.window and width < self.closed_width
                 and norm > self.min_norm and self.similarity >= self.cos)
        self.matches = self.matches + 1 if match else 0
        return self.matches >= self.confirm

    def apply(self, command, state, predicted_width):
        """command (18,) with the right width overridden while holding; also 'open', 'release' or None."""
        command = np.array(command, dtype=np.float64, copy=True)
        missed, event = self.observe(state), None
        if self.held is not None:
            self.held += 1
            ready = self.held >= self.hold and (self.returned or not self.return_arm)
            if self.held >= self.max_hold or (ready and predicted_width > self.open_above):
                self.held, event = None, 'release'
        elif missed and self.retries < self.max_retries:
            self.retries += 1
            self.held, self.matches, event = 0, 0, 'open'
            self.width = float(np.clip(state[RIGHT_WIDTH], 0.0, self.open_width))
        if self.width is not None:
            target = self.open_width if self.held is not None else command[RIGHT_WIDTH]
            # Rate-limited both ways, so handing back a closed command is a normal close and not a jump.
            self.width = float(np.clip(target, self.width - self.rate, self.width + self.rate))
            command[RIGHT_WIDTH] = self.width
            if self.held is None and self.width == target:
                self.width = None
        if self.return_arm:
            event = self._move_arms(command, state, event)
        return command, event

    def _move_arms(self, command, state, event):
        """Retrace / hold the returning arm(s) and blend the hand-overs, in place; returns the event of this step."""
        is_open = state[RIGHT_WIDTH] >= self.open_above
        returning = ('left', 'right') if self.return_left else ('right',)
        if event == 'open':
            self.back, self.returned = list(self.path), False
            last = command if self.sent is None else self.sent
            self.pose, self.left_width = last[self.moved].copy(), last[LEFT_WIDTH]
            for arm in returning:
                self.blend.pop(arm, None)
        elif event == 'release':
            for arm in returning:
                self.blend[arm] = (self.sent[self.ARMS[arm]].copy(), 1.0)
        if self.after_reset:
            if not self.return_left:
                self.blend['left'] = (self.sent[self.ARMS['left']].copy(), 1.0)
            self.after_reset = False
        for arm, (start, weight) in list(self.blend.items()):
            # A convex combination of two valid commands stays inside the joint limits.
            command[self.ARMS[arm]] = weight * start + (1 - weight) * command[self.ARMS[arm]]
            weight -= 1 / self.BLEND_STEPS
            if weight > 1e-9:
                self.blend[arm] = (start, weight)
            else:
                del self.blend[arm]
        if self.held is not None:
            if is_open and self.held > 0 and not self.returned:     # never drag the arm with the gripper closed
                if self.back:
                    self.pose = self.back.pop()
                else:
                    self.returned = self.after_reset = True
                    event = 'returned'
            command[self.moved] = self.pose
            if self.return_left:
                command[LEFT_WIDTH] = self.left_width
        if is_open:
            self.path = [command[self.moved].copy()]
        elif self.path:
            self.path.append(command[self.moved].copy())
        self.sent = command.copy()
        return event


class ChunkPolicy:
    image_modes = ('rgb',)
    aac = None
    gripper_agg_weight = None       # --gripper-agg-weight; None = the grippers are ensembled like every other channel
    gripper_close_below, gripper_open_above = 0.025, 0.035      # m, as BinaryGrippers
    gripper_keep = 3                # steps of a gripper stroke; newest queries kept when older plans are dropped
    gripper_fade = 10               # steps over which the older plans of the arm lose their weight

    def __init__(self, checkpoint, device, adoption_length, temporal_agg, agg_weight, agg_steps):
        with checkpoint.with_name('config.yaml').open() as file:
            config = yaml.safe_load(file)
        self.aac_settings = config.get('adaptive_chunking', {})
        self.image_mode = config.get('image_mode', 'rgb')
        if self.image_mode not in self.image_modes:
            raise ValueError(f'Checkpoint image_mode={self.image_mode}; this controller accepts {self.image_modes}')
        if (config['state_dim'] != 216 or config['camera_names'] != ['camera_right']
                or config['policy_class'] != 'ACT'):
            raise ValueError('Expected a 216-channel ACT checkpoint with camera_right')
        self.num_queries = int(config['num_queries'])
        self.temporal_agg = temporal_agg
        self.agg_weight = agg_weight
        self.agg_steps = agg_steps
        if temporal_agg:
            if not 1 <= agg_steps <= self.num_queries:
                raise ValueError(f"temporal_agg_steps must be in [1, {self.num_queries}]")
            self.length = self.num_queries
        else:
            if not 1 <= adoption_length <= self.num_queries:
                raise ValueError(f"adoption_length must be in [1, {self.num_queries}]")
            self.length = adoption_length
        self.pending = deque()
        self.chunks = deque()
        self.gripper_from, self.gripper_closed = {}, {}
        self.time = 0
        self.device = device
        self.model = ACTPolicy(dict(config, device=device, pretrained_backbone=False), model_argv=[])
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.model.eval()
        # ⑬ (src/modality_split_act.py): read from the checkpoint folder, so the split is on exactly for checkpoints trained with it.
        self.modality_split = install_modality_split(self.model, checkpoint.parent)
        with np.load(checkpoint.with_name('dataset_stats.npz')) as stats:
            self.qmean, self.qstd, self.amean, self.astd = [
                vector(stats[key], 216, key)
                for key in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')
            ]
        if (self.qstd <= 0).any() or (self.astd <= 0).any():
            raise ValueError('Invalid checkpoint normalization standard deviations')
        # A checkpoint trained with --tactile_empty_pattern sees the right tactile with the empty-close pattern removed
        # (src/tactile_empty_pattern.py); read from its folder, so it is on exactly for such checkpoints.
        self.empty_pattern = checkpoint_pattern(checkpoint.parent, config)

    def configure_aac(self, args, episode_id=None):
        mode, config = resolve_aac(self.aac_settings, args, self.num_queries, self.temporal_agg)
        if config is not None:
            planner = AACInference(mode, config, args.output, episode_id or args.output.name)
            try:
                rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
                qpos, image = self._policy_inputs(rgb, self.qmean)
                planner.warmup(self.model, qpos, image, self._action_reference(self.qmean))
            except BaseException:
                planner.close()
                raise
            self.aac = planner

    def warmup(self):
        """Pay the first-forward CUDA cost before observation ages are measured."""
        rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
        state = np.array(self.qmean, dtype=np.float64, copy=True)
        elapsed = []
        with torch.inference_mode():
            for _ in range(2):
                started = time.monotonic()
                self._normalized_chunk(rgb, state)
                if self.device != 'cpu':
                    torch.cuda.synchronize(self.device)
                elapsed.append(time.monotonic() - started)
        return elapsed

    def reset(self):
        self.pending.clear()
        self.chunks.clear()
        self.gripper_from, self.gripper_closed = {}, {}
        self.time = 0

    def needs_query(self):
        if self.temporal_agg:
            return self.time % self.agg_steps == 0
        return not self.pending

    @torch.inference_mode()
    def adopted_actions(self, rgb, state, timestep=0):
        """Return the next adopted actions without consuming the queued chunk."""
        raw, length = self._query(rgb, state, timestep)
        actions = np.asarray(raw[:length]) * self.astd + self.amean
        if actions.shape != (length, 216) or not np.isfinite(actions).all():
            raise ValueError('Nonfinite ACT prediction')
        return np.array(actions, dtype=np.float64, copy=True)

    def _policy_inputs(self, rgb, state):
        pixels = np.asarray(Image.fromarray(rgb).resize((320, 240), Image.BILINEAR))
        image = torch.tensor(pixels, device=self.device).permute(2, 0, 1).float() / 255
        if self.empty_pattern is not None:
            state = self.empty_pattern.apply(state)
        qpos = torch.as_tensor((state - self.qmean) / self.qstd,
                               dtype=torch.float32, device=self.device)
        return qpos[None], image[None, None]

    def _action_reference(self, state):
        return torch.as_tensor((state - self.amean) / self.astd, device=self.device, dtype=torch.float32)

    def _query(self, rgb, state, timestep):
        if self.aac is None:
            return self._normalized_chunk(rgb, state), self.length
        qpos, image = self._policy_inputs(rgb, state)
        reference = self._action_reference(state)
        return self.aac.query(self.model, qpos, image, reference, timestep, self.length)

    def _normalized_chunk(self, rgb, state):
        qpos, image = self._policy_inputs(rgb, state)
        chunk = self.model(qpos, image)[0].detach().cpu().numpy()
        if chunk.shape != (self.num_queries, 216) or not np.isfinite(chunk).all():
            raise ValueError('Nonfinite or unexpected ACT prediction')
        return chunk

    def _reopening_grippers(self, raw, covered, queries, weights, state, t):
        """Let a closed gripper reopen when the newest plans say so (in place on raw, the normalized action).

        A close is planned about 1 s ahead: the head of every new chunk still says open, and the gripper closes
        because the older chunks reach their close. That stays as it is. A reopening after closing on nothing is
        the opposite: every new chunk opens at its head and closes again later, so the older chunks average it away.
        So for a closed gripper, the plans queried since it finished closing (observed width below the close
        threshold for `gripper_keep` steps; plans made while it was open cannot ask to reopen) are ensembled
        newest first (newest query weight 1, then exp(-k), ...). When there are `gripper_keep` of them and that
        width is above the open threshold, the older plans of this gripper and of its arm are dropped: their
        ensemble continues from the last `gripper_keep` queries, as at the start of a run. The arm is included
        because the plans made while the gripper was closed move it on with the task, against the new plans that
        bring it back for another grasp (2026-12-20: 10-13 deg planned, 3-5 deg commanded after averaging).
        For the arm the older plans fade out over `gripper_fade` steps: dropping them at once would step the arm
        command by 5-9 deg (usual step 0.2 deg). The other arm and the predicted tactile are not touched."""
        for finger in (LEFT_WIDTH, RIGHT_WIDTH):
            if state[finger] >= self.gripper_close_below:
                self.gripper_closed.pop(finger, None)
            else:
                recent = queries >= self.gripper_closed.setdefault(finger, t) + self.gripper_keep
                if recent.sum() >= self.gripper_keep:
                    newest = np.exp(-self.gripper_agg_weight * (len(covered) - 1 - np.arange(len(covered))))[recent]
                    planned = newest @ covered[recent, finger] / newest.sum() * self.astd[finger] + self.amean[finger]
                    if planned > self.gripper_open_above:
                        start, dropped, _ = self.gripper_from.get(finger, (-1, -1, -1))
                        gone = start if t - dropped >= self.gripper_fade else _       # plans that had already faded out
                        self.gripper_from[finger] = (t - self.gripper_keep + 1, t, gone)
            if finger not in self.gripper_from:
                continue
            start, dropped, gone = self.gripper_from[finger]
            if (queries >= start).all():
                continue
            hand = weights * (queries >= start)
            raw[[finger, finger + 1]] = hand @ covered[:, [finger, finger + 1]] / hand.sum()
            fade = max(0., 1 - (t - dropped) / self.gripper_fade)
            arm = weights * np.where(queries >= start, 1., fade * (queries >= gone))
            raw[finger - 7:finger] = arm @ covered[:, finger - 7:finger] / arm.sum()

    def _denormalize(self, raw):
        action = np.asarray(raw) * self.astd + self.amean
        if action.shape != (216,) or not np.isfinite(action).all():
            raise ValueError('Nonfinite ACT prediction')
        return action

    @torch.inference_mode()
    def step(self, rgb, state, timestep=0):
        if self.temporal_agg:
            return self._ensemble_step(rgb, state, timestep)
        if self.needs_query():
            actions = self.adopted_actions(rgb, state, timestep)
            self.pending.extend(actions)
            self.active_length = len(actions)
        offset = self.active_length - len(self.pending)
        return offset, self.pending.popleft()

    def _ensemble_step(self, rgb, state, timestep):
        """Match test.py: oldest covering query has weight 1, then exp(-k), exp(-2k), ..."""
        t = self.time
        if self.needs_query():
            chunk, _ = self._query(rgb, state, timestep)
            self.chunks.append((t, chunk))
        while self.chunks and t - self.chunks[0][0] >= self.num_queries:
            self.chunks.popleft()
        queries = np.array([query for query, _ in self.chunks if 0 <= t - query < self.num_queries])
        covered = [chunk[t - query] for query, chunk in self.chunks if 0 <= t - query < self.num_queries]
        if not covered:
            raise RuntimeError('No temporal ensemble predictions cover this step')
        covered = np.stack(covered)
        weights = np.exp(-self.agg_weight * np.arange(len(covered)))
        weights /= weights.sum()
        raw = weights @ covered
        if self.gripper_agg_weight is not None:
            self._reopening_grippers(raw, covered, queries, weights, state, t)
        action = self._denormalize(raw)
        self.time += 1
        return t % self.agg_steps, action


class ToroboCommands:
    """Use the ShareSet controller groups and URDF finger/mimic relation."""
    def __init__(self, rospy, args):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        self.rospy = rospy
        self.trajectory = JointTrajectory
        self.point = JointTrajectoryPoint
        joints = {j.attrib['name']: j for j in ET.fromstring(rospy.get_param('/torobo/robot_description')).findall('joint')}
        limits = [joints[name].find('limit').attrib for name in JOINT_NAMES]
        self.lower = vector([v['lower'] for v in limits], 18, 'lower limits')
        self.upper = vector([v['upper'] for v in limits], 18, 'upper limits')
        self.mimic = {}
        for i in (8, 17):
            mimic = joints[JOINT_NAMES[i]].find('mimic')
            if mimic is None or mimic.get('joint') != JOINT_NAMES[i - 1]:
                raise ValueError(f'Unexpected URDF mimic for {JOINT_NAMES[i]}')
            self.mimic[i] = (float(mimic.get('multiplier', 1)), float(mimic.get('offset', 0)))
        self.period = 1 / args.control_freq
        self.publishers = {topic: rospy.Publisher(topic, JointTrajectory, queue_size=1)
                           for topic in COMMAND_GROUPS}

    def send(self, target):
        target = target.copy()
        fingers = [i for i, name in enumerate(JOINT_NAMES) if name.endswith('/finger_joint')]
        target[fingers] = np.clip(target[fingers], self.lower[fingers], self.upper[fingers])
        for i, (multiplier, offset) in self.mimic.items():
            target[i] = np.clip(target[i - 1] * multiplier + offset, self.lower[i], self.upper[i])
        vector(target, 18, 'command')
        arms = [i for i, name in enumerate(JOINT_NAMES) if '/gripper/' not in name]
        outside = [i for i in arms if target[i] < self.lower[i] or target[i] > self.upper[i]]
        if outside:
            details = '; '.join(
                f'{JOINT_NAMES[i]} target={target[i]:.6g} limits=[{self.lower[i]:.6g}, {self.upper[i]:.6g}]'
                for i in outside)
            raise ValueError(f'Command exceeds URDF limits: {details}')
        stamp = self.rospy.Time.now()
        for topic, indices in COMMAND_GROUPS.items():
            msg = self.trajectory()
            msg.header.stamp = stamp
            msg.joint_names = [JOINT_NAMES[i] for i in indices]
            point = self.point()
            point.positions = [float(target[i]) for i in indices]
            point.velocities = point.accelerations = point.effort = [0.] * len(indices)
            point.time_from_start = self.rospy.Duration(self.period)
            msg.points = [point]
            self.publishers[topic].publish(msg)
        return target


def run(args):
    import rospy

    rospy.init_node('rt_control_act_xela', anonymous=True)
    device = 'cpu' if args.device < 0 else f'cuda:{args.device}'
    policy = ChunkPolicy(args.ckpt_path, device, args.adoption_length,
                         args.temporal_agg, args.temporal_agg_weight, args.temporal_agg_steps)
    policy.gripper_agg_weight = getattr(args, 'gripper_agg_weight', None)
    if policy.gripper_agg_weight is not None:
        policy.gripper_close_below, policy.gripper_open_above = args.binary_gripper_close_below, args.binary_gripper_open_above
        policy.gripper_fade = args.gripper_agg_fade
    first, steady = policy.warmup()
    rospy.loginfo(f'ACT forward warmup on {device}: first {first:.2f}s, next {steady:.2f}s')
    if steady >= args.max_age:
        rospy.logwarn(
            f'ACT inference {steady:.2f}s exceeds --max-age {args.max_age:.2f}s. '
            'A command would be rejected as stale.')
    run_controller(rospy, args, policy, run_steps)


def subscribe_robot(rospy, obs):
    """Sample ~1 kHz ToroboState without decoding every packet into Python objects."""
    from rospy.msg import AnyMsg
    from torobo_sensor_msgs.msg import ToroboState

    next_ok = [0.0]
    typed = {'on': False}

    def accept(msg, now):
        stamp = now
        header = getattr(msg, 'header', None)
        if header is not None and header.stamp.to_sec() > 0:
            stamp -= max(0., (rospy.Time.now() - header.stamp).to_sec())
        obs.robot(msg, stamp)

    def typed_receive(msg):
        now = time.monotonic()
        if now < next_ok[0]:
            return
        next_ok[0] = now + INPUT_SAMPLE_PERIOD
        try:
            accept(msg, now)
        except (ValueError, IndexError, KeyError, TypeError) as error:
            rospy.logwarn_throttle(2, f'{ROBOT_TOPIC}: {error}')

    def raw_receive(msg):
        if typed['on']:
            return
        now = time.monotonic()
        if now < next_ok[0]:
            return
        next_ok[0] = now + INPUT_SAMPLE_PERIOD
        try:
            state = ToroboState()
            state.deserialize(msg._buff)
        except Exception as error:
            typed['on'] = True
            rospy.logwarn(
                f'{ROBOT_TOPIC}: undecoded sample failed ({error}); '
                'falling back to decoded messages')
            rospy.Subscriber(ROBOT_TOPIC, ToroboState, typed_receive, queue_size=1)
            return
        try:
            accept(state, now)
        except (ValueError, IndexError, KeyError, TypeError) as error:
            rospy.logwarn_throttle(2, f'{ROBOT_TOPIC}: {error}')

    rospy.Subscriber(ROBOT_TOPIC, AnyMsg, raw_receive, queue_size=1, buff_size=2**20)
    rospy.loginfo(f'{ROBOT_TOPIC}: keeping {1 / INPUT_SAMPLE_PERIOD:.0f} samples/s')


def run_controller(rospy, args, policy, step_loop):
    from sensor_msgs.msg import Image as RosImage

    commands = ToroboCommands(rospy, args) if args.execute else None
    obs = Observations()

    def subscribe(topic, message, callback, **kwargs):
        def receive(msg):
            stamp = time.monotonic()
            header = getattr(msg, 'header', None)
            if header is not None and header.stamp.to_sec() > 0:
                stamp -= max(0., (rospy.Time.now() - header.stamp).to_sec())
            try:
                callback(msg, stamp)
            except (ValueError, IndexError, KeyError, TypeError) as error:
                rospy.logwarn_throttle(2, f'{topic}: {error}')
        rospy.Subscriber(topic, message, receive, queue_size=1, **kwargs)

    subscribe_robot(rospy, obs)
    subscribe(CAMERA_TOPIC, RosImage, lambda msg, t: obs.update(
        'image', camera_rgb(msg), t), buff_size=2**24)
    sockets = []
    stop = threading.Event()

    def close():
        stop.set()
        for socket in sockets:
            socket.close()

    rospy.on_shutdown(close)
    try:
        if args.tactile_topic:
            from std_msgs.msg import Float64MultiArray
            subscribe(args.tactile_topic, Float64MultiArray, lambda msg, t: obs.tactile_topic(msg.data, t))
        else:
            from websocket import WebSocketApp

            def follow(bus, url):
                next_ok = [0.0]

                def receive(ws, payload):
                    now = time.monotonic()
                    if now < next_ok[0]:
                        return
                    next_ok[0] = now + INPUT_SAMPLE_PERIOD
                    try:
                        obs.bus(bus, payload, now)
                    except (ValueError, TypeError, KeyError) as error:
                        rospy.logwarn_throttle(2, f'{bus}: {error}')
                socket = WebSocketApp(url, on_message=receive)
                sockets.append(socket)
                while not stop.is_set():
                    socket.run_forever()
                    if not stop.is_set():
                        rospy.logwarn_throttle(5, f'Reconnecting {bus} at {url}')
                        stop.wait(0.5)
            for bus, url in [('can0', args.xela_can0), ('can1', args.xela_can1)]:
                threading.Thread(target=follow, args=(bus, url), daemon=True).start()

        policy.configure_aac(args)
        step_loop(rospy, args, policy, obs, commands)
    finally:
        close()
        if policy.aac is not None:
            policy.aac.close()


def run_steps(rospy, args, policy, obs, commands):
    if (args.output / 'inference.csv').exists():    # before run.json is written: it must keep describing that run
        raise FileExistsError(f'{args.output} already holds a run; choose another --output')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        (args.output / 'inputs').mkdir(exist_ok=True)
    # Which checkpoint and options produced this run (read by prepare_online_eval.py).
    (args.output / 'run.json').write_text(json.dumps(
        {'started': datetime.now().isoformat(timespec='seconds'), 'controller': Path(__file__).name,
         **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         **({'modality_split': policy.modality_split} if getattr(policy, 'modality_split', None) else {})}, indent=2))
    path = args.output / 'inference.csv'
    rate = rospy.Rate(args.control_freq)
    filters = StateFilter()
    step = 0
    last_image = None
    tactile_source = args.tactile_topic or f'{args.xela_can0}, {args.xela_can1}'
    if policy.aac is not None and policy.aac.mode == 'adaptive':
        mode = f'adaptive AAC horizon {policy.aac.config.min_chunk_size}–{policy.aac.config.max_chunk_size}'
    elif args.temporal_agg:
        mode = (f'temporal ensemble weight={args.temporal_agg_weight}, '
                f'query every {args.temporal_agg_steps} step(s)')
        if getattr(args, 'gripper_agg_weight', None) is not None:
            mode += f', a closed gripper reopens on the newest plans and drops the older plans of its side (weight={args.gripper_agg_weight})'
    else:
        mode = f'adoption length {args.adoption_length}'
    j6 = RightJ6Offset(getattr(args, 'right_j6_offset_deg', 0.0), getattr(args, 'right_j6_offset_ramp', 20),
                       getattr(args, 'right_j6_offset_close_width', 0.035),
                       *getattr(args, 'right_j6_offset_torque_range', (0.0, 1.0)))
    if j6.enabled:
        rospy.logwarn(f'Right joint_6 command offset {args.right_j6_offset_deg:+.2f} deg until the right close '
                      f'(ramp {args.right_j6_offset_ramp} steps, torque range {j6.torque_range})')
    grippers = None
    if getattr(args, 'binary_gripper', False):
        grippers = BinaryGrippers(args.binary_gripper_close_below, args.binary_gripper_open_above,
                                  steps=args.binary_gripper_steps)
        rospy.logwarn(f'Binary gripper command: close below {1000 * grippers.close_below:.0f} mm, reopen above '
                      f'{1000 * grippers.open_above:.0f} mm, {args.binary_gripper_steps} steps per stroke')
    reopen = None
    if getattr(args, 'right_miss_reopen', False):
        reopen = RightMissReopen(args.right_miss_cos, args.right_miss_confirm, args.right_miss_window,
                                 args.right_miss_hold, args.right_miss_max_hold, args.right_miss_max_retries,
                                 return_arm=args.right_miss_return_arm,
                                 return_left=args.right_miss_return_left)
        rospy.logwarn(f'Right gripper is forced open after a finger-on-finger close (cos >= {reopen.cos}, '
                      f'{reopen.confirm} steps, at most {reopen.max_retries} times). ' +
                      ('Both arms return to their pose before the close; the left gripper keeps its command.'
                       if reopen.return_left else 'The right arm returns to its pose before the close; the left arm keeps moving.'
                       if reopen.return_arm else 'Both arms keep moving.'))
    rospy.loginfo(f'XELA input: {tactile_source}. {mode}. Warming up 30 observations. Log: {path}')
    raw_path = args.output / 'raw_state.csv'
    with path.open('x', newline='') as file, \
            (raw_path.open('w', newline='') if args.save_inputs else nullcontext()) as raw_file:
        writer = csv.writer(file)
        if raw_file is not None:
            # Every observation given to StateFilter, unfiltered, so that the offline (centred) filter of the
            # training data can be applied later. step = -1 while the filter is warming up.
            raw_writer = csv.writer(raw_file)
            raw_writer.writerow(['step', 'image_monotonic_s'] + [f'angle_{i}' for i in range(18)] +
                                [f'torque_{i}' for i in range(18)] + [f'tactile_{i}' for i in range(180)])
        writer.writerow(['step', 'image_monotonic_s', 'chunk_offset', 'published'] +
                        [f'observed_{i}' for i in range(216)] +
                        [f'predicted_{i}' for i in range(216)] + list(JOINT_NAMES) +
                        (['right_j6_offset_rad'] if j6.enabled else []) +
                        (['right_miss_cos', 'right_miss_hold'] if reopen is not None else []))
        while not rospy.is_shutdown() and step < args.steps:
            now = time.monotonic()
            if last_image is not None and now - last_image > args.max_age:
                policy.reset()
                filters = StateFilter()
                last_image = None
            frame, waiting = obs.snapshot(now, args.max_age, last_image)
            if frame is None:
                if waiting != 'no new right camera frame' or policy.aac is None or policy.aac.mode != 'adaptive':
                    policy.pending.clear()
                rospy.logwarn_throttle(5, f'Waiting for inputs: {waiting}')
            else:
                last_image, oldest, rgb, angles, torque, touch = frame
                state = filters.observe(angles, torque, touch)
                if raw_file is not None:
                    raw_writer.writerow([-1 if state is None else step, last_image, *angles, *torque, *touch])
                    raw_file.flush()
                if state is not None:
                    started = time.monotonic()
                    offset, prediction = policy.step(rgb, state, step)
                    inferred = time.monotonic()
                    released = j6.released
                    j6_offset = j6.update(state[:18], state[18:36])  # filtered torque, as in the demos
                    if j6.released and not released:
                        rospy.logwarn(f'Right joint_6 offset released at step {step}: {j6.released}')
                    command = [None] * len(JOINT_NAMES)
                    if commands is not None:
                        age = inferred - oldest
                        if age > args.max_age:
                            raise RuntimeError(
                                'Observation expired before command publication '
                                f'(age {age:.2f}s, inference {inferred - started:.2f}s, '
                                f'limit {args.max_age:.2f}s)')
                        target = RightJ6Offset.apply(prediction[:18], j6_offset, commands.lower, commands.upper)
                        if grippers is not None:
                            target, switched = grippers.apply(target, state)
                            for side, closed in switched:
                                rospy.loginfo(f'{side} gripper {"closes" if closed else "opens"} at step {step}')
                        if reopen is not None:
                            target, event = reopen.apply(target, state, prediction[RIGHT_WIDTH])
                            if event == 'open':
                                rospy.logwarn(f'Right grasp missed: forced open at step {step} '
                                              f'({reopen.retries}/{reopen.max_retries}, cos {reopen.similarity:.2f})')
                            elif event == 'returned':
                                policy.reset()      # drop the plans made while it believed in the grasp
                                rospy.loginfo(f'{"Both arms are" if reopen.return_left else "Right arm is"} back at the pose before the close at step {step}')
                            elif event == 'release':
                                rospy.loginfo(f'Right gripper handed back to the model at step {step}')
                        command = commands.send(target)
                    writer.writerow([step, last_image, offset, bool(commands)] +
                                    [*state, *prediction, *command] + ([j6_offset] if j6.enabled else []) +
                                    ([reopen.similarity, 0 if reopen.held is None else 2 if reopen.returned else 1] if reopen is not None else []))
                    file.flush()
                    if args.save_inputs:
                        resized = np.asarray(Image.fromarray(rgb).resize((320, 240), Image.BILINEAR))
                        Image.fromarray(resized).save(args.output / 'inputs' / f'{step:06d}.png')
                    step += 1
            rate.sleep()


def controller_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--ckpt_path', type=Path, required=True)
    parser.add_argument('--device', type=int, default=0, help='CUDA index, or -1 for CPU')
    parser.add_argument('--control_freq', type=float, default=10., help='Observation and action rate in Hz')
    parser.add_argument('--adoption_length', type=int, default=1,
                        help='Actions per ACT query when temporal ensembling is off')
    parser.add_argument('--temporal-agg', action='store_true',
                        help='Ensemble overlapping ACT chunks the same way as test.py')
    parser.add_argument('--temporal-agg-weight', type=float, default=0.01,
                        help='Ensemble coefficient k. Oldest query has weight 1, then exp(-k), exp(-2k), ...')
    parser.add_argument('--temporal-agg-steps', type=int, default=1,
                        help='Control steps between ACT queries while ensembling')
    parser.add_argument('--gripper-agg-weight', type=float,
                        help='Let a closed gripper reopen on the newest plans: when the newest-first ensemble of its '
                             'width (newest query weight 1, then exp(-k), exp(-2k), ...; 1 = about the last 2 queries '
                             'decide) is above --binary-gripper-open-above, the older plans of that gripper and of '
                             'its arm are dropped. Closing and everything else keep --temporal-agg-weight. Needs '
                             '--temporal-agg and --binary-gripper. Off when not given')
    parser.add_argument('--gripper-agg-fade', type=int, default=10,
                        help='With --gripper-agg-weight: control steps over which the older plans of the arm lose '
                             'their weight after the reopening (1 = at once: steps the arm command by 5-9 deg; '
                             '10: at most about 2 deg per step, demos 99 %% 3.9 deg; 20: about 1 deg, less motion)')
    parser.add_argument('--steps', type=int, default=190)
    parser.add_argument('--xela-can0', default='ws://127.0.0.1:5000')
    parser.add_argument('--xela-can1', default='ws://127.0.0.1:5001')
    parser.add_argument('--tactile-topic', help='ShareSet bridge ROS topic, e.g. /xela/tactile')
    parser.add_argument('--max-age', type=float, default=0.5, help='Maximum observation age in seconds')
    parser.add_argument('--execute', action='store_true', help='Publish predicted joint positions')
    parser.add_argument('--save-inputs', action='store_true',
                        help='Save each 320x240 model-input PNG and the unfiltered angles, torques and tactile '
                             'values (raw_state.csv) next to inference.csv')
    parser.add_argument('--output', type=Path, default=Path('output/online') /
                        datetime.now().strftime('act_xela_%Y%m%d_%H%M%S_%f'))
    add_aac_options(parser)
    return parser


def add_right_j6_offset_options(parser):
    group = parser.add_argument_group(
        'right joint_6 offset (off by default; docs/real_robot_tacaug.md §6.4)',
        'Add a fixed offset to the right joint_6 command until the right gripper closes. Only the target moves; '
        'the joint stays as soft as before. Released for the rest of the run (ramped out) at the right close '
        'or when the measured torque leaves the demonstrated free-space range.')
    group.add_argument('--right-j6-offset-deg', type=float, default=0.0,
                       help='Offset in degrees (0 = off). Measure the tracking error with the corrected '
                            'joint_6 controller first; runs before 2026-12-15 never moved joint_6')
    group.add_argument('--right-j6-offset-ramp', type=int, default=20,
                       help='Control steps to ramp the offset in at the start and out at the release')
    group.add_argument('--right-j6-offset-close-width', type=float, default=0.035,
                       help='Release when the observed right gripper width falls below this (m)')
    group.add_argument('--right-j6-offset-torque-range', type=float, nargs=2, default=(0.0, 1.0),
                       metavar=('LOW', 'HIGH'),
                       help='Release when the measured right joint_6 torque leaves [LOW, HIGH]. Before the right '
                            'close it stayed within 0.23-0.80 in the demos (0.1-99.9 %%) and 0.22-0.77 on the robot')


def add_binary_gripper_options(parser):
    group = parser.add_argument_group(
        'binary gripper command (off by default; docs/real_robot_sceneshift.md §10)',
        'Keep each gripper fully open until the predicted width falls below a threshold, then close it as fast as '
        'in the demos. Arm joints are unchanged; predicted_* in inference.csv stays the model output.')
    group.add_argument('--binary-gripper', action='store_true', help='Turn it on for both grippers')
    group.add_argument('--binary-gripper-close-below', type=float, default=0.025,
                       help='Close when the predicted width falls below this (m)')
    group.add_argument('--binary-gripper-open-above', type=float, default=0.035,
                       help='Reopen when the predicted width rises above this (m)')
    group.add_argument('--binary-gripper-steps', type=int, default=3,
                       help='Control steps for a full stroke (demos: 3 at 10 Hz)')


def add_right_miss_options(parser):
    group = parser.add_argument_group(
        'reopen the right gripper after a miss (off by default; docs/real_robot_sceneshift.md §12)',
        'When the right fingers close on each other (known taxel pattern), command the right gripper open and then '
        'hand it back to the model. Works with --execute only.')
    group.add_argument('--right-miss-reopen', action='store_true', help='Turn it on')
    group.add_argument('--right-miss-return-arm', action='store_true',
                       help='While it is open, also move the right arm back to its pose just before the close and '
                            'restart the model plans there (needs --right-miss-reopen). The left arm is not held')
    group.add_argument('--right-miss-return-left', action='store_true',
                       help='Also return the left arm to its pose just before the right close, with the left gripper '
                            'command unchanged, until the hand-back (needs --right-miss-return-arm)')
    group.add_argument('--right-miss-cos', type=float, default=0.9,
                       help='Minimum cosine to the finger-on-finger pattern (misses 0.99-1.00, grasps 0.3-0.7)')
    group.add_argument('--right-miss-confirm', type=int, default=5, help='Consecutive matching steps needed')
    group.add_argument('--right-miss-window', type=int, default=20,
                       help='Only look this many steps after the right close')
    group.add_argument('--right-miss-hold', type=int, default=10, help='Minimum steps to hold the gripper open')
    group.add_argument('--right-miss-max-hold', type=int, default=50,
                       help='Hand back after this many steps even if the model still wants it closed')
    group.add_argument('--right-miss-max-retries', type=int, default=3, help='Forced openings per run')


def parse_args(argv=None, *, parser=None):
    own_options = parser is None
    if parser is None:
        parser = controller_parser()
        add_right_j6_offset_options(parser)
        add_binary_gripper_options(parser)
        add_right_miss_options(parser)
    args = parser.parse_args(argv)
    if own_options:
        if not 0 < args.binary_gripper_close_below < args.binary_gripper_open_above < 0.05:
            parser.error('binary gripper thresholds need 0 < close-below < open-above < 0.05 m')
        if args.binary_gripper_steps < 1:
            parser.error('--binary-gripper-steps must be at least 1')
        if args.right_miss_return_arm and not args.right_miss_reopen:
            parser.error('--right-miss-return-arm needs --right-miss-reopen')
        if args.right_miss_return_left and not args.right_miss_return_arm:
            parser.error('--right-miss-return-left needs --right-miss-return-arm')
        if not 0 < args.right_miss_cos <= 1:
            parser.error('--right-miss-cos must be in (0, 1]')
        if min(args.right_miss_confirm, args.right_miss_hold, args.right_miss_max_retries) < 1:
            parser.error('--right-miss-confirm, -hold and -max-retries must be at least 1')
        if args.right_miss_window < args.right_miss_confirm or args.right_miss_max_hold < args.right_miss_hold:
            parser.error('need --right-miss-window >= -confirm and --right-miss-max-hold >= -hold')
        if not np.isfinite(args.right_j6_offset_deg) or abs(args.right_j6_offset_deg) > 10:
            parser.error('--right-j6-offset-deg must be within +-10 deg')
        if args.right_j6_offset_ramp < 1:
            parser.error('--right-j6-offset-ramp must be at least 1')
        low, high = args.right_j6_offset_torque_range
        if not low < high:
            parser.error('--right-j6-offset-torque-range needs LOW < HIGH')
    for key in ('control_freq', 'max_age', 'steps'):
        value = getattr(args, key)
        if not np.isfinite(value) or value <= 0:
            parser.error(f'{key} must be positive and finite')
    if args.temporal_agg and not np.isfinite(args.temporal_agg_weight):
        parser.error('temporal_agg_weight must be finite')
    if args.temporal_agg_steps < 1:
        parser.error('temporal_agg_steps must be at least 1')
    gripper_weight = getattr(args, 'gripper_agg_weight', None)
    if gripper_weight is not None:
        if not args.temporal_agg:
            parser.error('--gripper-agg-weight needs --temporal-agg')
        if not getattr(args, 'binary_gripper', False):
            parser.error('--gripper-agg-weight needs --binary-gripper')
        if not np.isfinite(gripper_weight) or gripper_weight < 0:
            parser.error('--gripper-agg-weight must be finite and not negative')
        if args.gripper_agg_fade < 1:
            parser.error('--gripper-agg-fade must be at least 1')
    return args


if __name__ == '__main__':
    run(parse_args())
