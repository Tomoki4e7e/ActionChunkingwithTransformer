#!/usr/bin/env python3
"""ROS1 Torobo inference for the 216-channel sock ACT checkpoints."""
import argparse
import csv
import json
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.signal import savgol_coeffs

from policy import ACTPolicy


JOINT_NAMES = tuple(
    name for side in ('left', 'right')
    for name in ([f'{side}_arm/joint_{i}' for i in range(1, 8)] +
                 [f'{side}_gripper/finger_joint', f'{side}_gripper/mimic_joint'])
)
COMMAND_GROUPS = {
    '/torobo/online_joint_upperarm_trajectory_controller/command': (*range(6), *range(9, 15)),
    '/torobo/online_joint_lowerarm_impedance_controller/command': (6, 15),
    '/torobo/left_gripper_controller/command': (7, 8),
    '/torobo/right_gripper_controller/command': (16, 17),
}
CAMERA_TOPIC = '/torobo/head/see3cam_right/camera/color/image_raw'
ROBOT_TOPIC = '/torobo/torobo_states'


def vector(values, width, label):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (width,) or not np.isfinite(values).all():
        raise ValueError(f'Expected {width} finite values for {label}, got {values.shape}')
    return values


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
            if not all(key in self.latest for key in ('image', 'robot', 'can0', 'can1')):
                return None
            oldest = min(stamp for stamp, _ in self.latest.values())
            image_time, rgb = self.latest['image']
            if now - oldest > max_age or image_time == last_image:
                return None
            angles, torque = self.latest['robot'][1]
            touch = np.concatenate((self.latest['can0'][1], self.latest['can1'][1]))
        return image_time, oldest, rgb, angles, torque, touch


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


class ChunkPolicy:
    def __init__(self, checkpoint, device, adoption_length):
        with checkpoint.with_name('config.yaml').open() as file:
            config = yaml.safe_load(file)
        if (config['state_dim'] != 216 or config['camera_names'] != ['camera_right']
                or config['policy_class'] != 'ACT'):
            raise ValueError('Expected a 216-channel ACT checkpoint with camera_right')
        if not 1 <= adoption_length <= config['num_queries']:
            raise ValueError(f"adoption_length must be in [1, {config['num_queries']}]")
        self.length = adoption_length
        self.pending = deque()
        self.device = device
        self.model = ACTPolicy(dict(config, device=device, pretrained_backbone=False), model_argv=[])
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.model.eval()
        with np.load(checkpoint.with_name('dataset_stats.npz')) as stats:
            self.qmean, self.qstd, self.amean, self.astd = [
                vector(stats[key], 216, key)
                for key in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')
            ]
        if (self.qstd <= 0).any() or (self.astd <= 0).any():
            raise ValueError('Invalid checkpoint normalization standard deviations')

    @torch.inference_mode()
    def step(self, rgb, state):
        if not self.pending:
            pixels = np.asarray(Image.fromarray(rgb).resize((320, 240), Image.BILINEAR))
            image = torch.tensor(pixels, device=self.device).permute(2, 0, 1).float() / 255
            qpos = torch.as_tensor((state - self.qmean) / self.qstd,
                                   dtype=torch.float32, device=self.device)
            chunk = self.model(qpos[None], image[None, None])[0, :self.length].cpu().numpy()
            actions = chunk * self.astd + self.amean
            if not np.isfinite(actions).all():
                raise ValueError('Nonfinite ACT prediction')
            self.pending.extend(actions)
        offset = self.length - len(self.pending)
        return offset, self.pending.popleft()


class ToroboCommands:
    """Use the ShareSet controller groups and URDF finger/mimic relation."""
    def __init__(self, rospy, args):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        self.rospy = rospy
        self.trajectory = JointTrajectory
        self.point = JointTrajectoryPoint
        joints = {j.attrib['name']: j for j in ET.fromstring(rospy.get_param('/robot_description')).findall('joint')}
        limits = [joints[name].find('limit').attrib for name in JOINT_NAMES]
        self.lower = vector([v['lower'] for v in limits], 18, 'lower limits')
        self.upper = vector([v['upper'] for v in limits], 18, 'upper limits')
        self.mimic = {}
        for i in (8, 17):
            mimic = joints[JOINT_NAMES[i]].find('mimic')
            if mimic is None or mimic.get('joint') != JOINT_NAMES[i - 1]:
                raise ValueError(f'Unexpected URDF mimic for {JOINT_NAMES[i]}')
            self.mimic[i] = (float(mimic.get('multiplier', 1)), float(mimic.get('offset', 0)))
        self.max_step = np.full(18, args.max_arm_step)
        self.max_step[[7, 8, 16, 17]] = args.max_finger_step
        self.period = 1 / args.control_freq
        self.publishers = {topic: rospy.Publisher(topic, JointTrajectory, queue_size=1)
                           for topic in COMMAND_GROUPS}

    def send(self, target, measured):
        target = target.copy()
        for i, (multiplier, offset) in self.mimic.items():
            target[i] = target[i - 1] * multiplier + offset
        vector(target, 18, 'command')
        if ((target < self.lower) | (target > self.upper) |
                (np.abs(target - measured) > self.max_step)).any():
            raise ValueError('Command exceeds URDF or step limits')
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
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image as RosImage
    from torobo_sensor_msgs.msg import ToroboState

    rospy.init_node('rt_control_act_xela', anonymous=True)
    device = 'cpu' if args.device < 0 else f'cuda:{args.device}'
    policy = ChunkPolicy(args.ckpt_path, device, args.adoption_length)
    commands = ToroboCommands(rospy, args) if args.execute else None
    bridge = CvBridge()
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

    subscribe(ROBOT_TOPIC, ToroboState, obs.robot)
    subscribe(CAMERA_TOPIC, RosImage, lambda msg, t: obs.update(
        'image', bridge.imgmsg_to_cv2(msg, 'rgb8'), t), buff_size=2**24)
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
                def receive(ws, payload):
                    try:
                        obs.bus(bus, payload, time.monotonic())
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

        run_steps(rospy, args, policy, obs, commands)
    finally:
        close()


def run_steps(rospy, args, policy, obs, commands):
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'inference.csv'
    rate = rospy.Rate(args.control_freq)
    filters = StateFilter()
    step = 0
    last_image = None
    rospy.loginfo(f'Waiting for camera, robot and XELA. Warming up 30 observations. Log: {path}')
    with path.open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['step', 'image_monotonic_s', 'chunk_offset', 'published'] +
                        [f'observed_{i}' for i in range(216)] +
                        [f'predicted_{i}' for i in range(216)] + list(JOINT_NAMES))
        while not rospy.is_shutdown() and step < args.steps:
            now = time.monotonic()
            if last_image is not None and now - last_image > args.max_age:
                policy.pending.clear()
                filters = StateFilter()
                last_image = None
            frame = obs.snapshot(now, args.max_age, last_image)
            if frame is None:
                policy.pending.clear()
                rospy.logwarn_throttle(5, 'Waiting for a fresh right camera, Torobo state and both XELA buses')
            else:
                last_image, oldest, rgb, angles, torque, touch = frame
                state = filters.observe(angles, torque, touch)
                if state is not None:
                    offset, prediction = policy.step(rgb, state)
                    command = [None] * len(JOINT_NAMES)
                    if commands is not None:
                        if time.monotonic() - oldest > args.max_age:
                            raise RuntimeError('Observation expired before command publication')
                        with obs.lock:
                            measured = obs.latest['robot'][1][0]
                        command = commands.send(prediction[:18], measured)
                    writer.writerow([step, last_image, offset, bool(commands)] +
                                    [*state, *prediction, *command])
                    file.flush()
                    step += 1
            rate.sleep()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt_path', type=Path, required=True)
    parser.add_argument('--device', type=int, default=0, help='CUDA index, or -1 for CPU')
    parser.add_argument('--control_freq', type=float, default=10., help='Observation and action rate in Hz')
    parser.add_argument('--adoption_length', type=int, default=1, help='Actions per ACT query, no ensembling')
    parser.add_argument('--steps', type=int, default=190)
    parser.add_argument('--xela-can0', default='ws://127.0.0.1:5000')
    parser.add_argument('--xela-can1', default='ws://127.0.0.1:5001')
    parser.add_argument('--tactile-topic', help='ShareSet bridge ROS topic, e.g. /xela/tactile')
    parser.add_argument('--max-age', type=float, default=0.5, help='Maximum observation age in seconds')
    parser.add_argument('--execute', action='store_true', help='Publish predicted joint positions')
    parser.add_argument('--max-arm-step', type=float, default=np.deg2rad(5), help='Radians per command')
    parser.add_argument('--max-finger-step', type=float, default=0.005, help='Meters per command')
    parser.add_argument('--output', type=Path, default=Path('output/online') /
                        datetime.now().strftime('act_xela_%Y%m%d_%H%M%S_%f'))
    args = parser.parse_args(argv)
    for key in ('control_freq', 'max_age', 'max_arm_step', 'max_finger_step', 'steps'):
        value = getattr(args, key)
        if not np.isfinite(value) or value <= 0:
            parser.error(f'{key} must be positive and finite')
    return args


if __name__ == '__main__':
    run(parse_args())
