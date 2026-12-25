#!/usr/bin/env python3
"""Data collection for the action selector: ④ (frozen) driven by its present average, with randomly chosen candidates in some blocks.

The control steps are cut into blocks of --segment-steps (10 steps = 1 s). Before the run starts, a seeded generator decides for
every block whether it is varied (probability --vary-prob) and which of the 5 candidates it then uses (all equally likely).
Nothing measured during the run (touch, gripper, time since a close) enters that decision. In a varied block the arm and the
grippers take the same candidate: the newest plan, or the mean of the plans made 1-4 / 5-14 / 15-29 / 30-49 steps ago
(definitions of analysis/offline_selector). All other blocks execute the plain average, as rt_control_ACT_xela.py
--temporal-agg --temporal-agg-weight 0.01 --binary-gripper without --gripper-agg-weight.

Limits on the 14 arm joints: a candidate stays within --arm-limit-deg of the average, is blended in and out over --blend-steps,
and no command moves a joint by more than --step-cap-deg from the one sent before. Keys: a = average for the rest of the run,
q = stop sending. This program has no emergency stop. Dry run unless --execute. docs/real_robot_selector_collection.md

rt_control_ACT_xela.py is imported and not changed."""
import csv
import hashlib
import json
import math
import os
import select
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import rt_control_ACT_xela as xela

# sha256 of ④: log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt
CKPT_SHA256 = 'b12b98350cbe223056ba9f67a5d52eeb01b6d4b06df13877ec9685a0d1526aae'
AVERAGE = 'avg'
BANDS = {'newest': (0, 1), 'age1_4': (1, 5), 'age5_14': (5, 15), 'age15_29': (15, 30), 'age30_49': (30, 50)}  # plan age, steps
NAMES = tuple(BANDS)
ARMS = np.r_[0:7, 9:16]
WIDTHS = [xela.LEFT_WIDTH, xela.RIGHT_WIDTH]
CHUNK_FILE, STEP_FILE, SCHEDULE_FILE = 'chunks.f32', 'selector.csv', 'selector.json'
GAP_LIMIT = 0.3         # s between two control steps; recorded ④ runs: at most 0.21
FIRST_LIMIT_DEG = 5.0   # first command from the measured pose; recorded ④ runs: at most 3.4
FAULT_LIMIT = 5         # consecutive held steps before the run ends


class Schedule:
    """The candidate of every block, drawn before the run. Both numbers are always drawn, so block b depends on the seed only."""

    def __init__(self, seed, steps, segment=10, probability=0.3):
        self.seed, self.segment, self.probability = int(seed), int(segment), float(probability)
        rng = np.random.default_rng(self.seed)
        self.blocks = []
        for _ in range(math.ceil(steps / self.segment)):
            varied, which = rng.random() < self.probability, int(rng.integers(len(NAMES)))
            self.blocks.append(NAMES[which] if varied else AVERAGE)

    def at(self, step):
        """(block, position in the block, scheduled choice, its probability)"""
        block = step // self.segment
        choice = self.blocks[block]
        return block, step % self.segment, choice, self.chance(choice)

    def chance(self, choice):
        return 1 - self.probability if choice == AVERAGE else self.probability / len(NAMES)


class CandidatePolicy(xela.ChunkPolicy):
    """ChunkPolicy with the candidates of the same step. The average is computed by ChunkPolicy itself."""

    def candidates(self):
        """(5, 18) after step(): mean of the cached plans of each age band for this step; nan where the band has no plan yet."""
        t = self.time - 1
        out = np.full((len(BANDS), 18), np.nan)
        for i, (low, high) in enumerate(BANDS.values()):
            covered = [chunk[t - query, :18] for query, chunk in self.chunks if low <= t - query < high]
            if covered:
                out[i] = np.mean(np.stack(covered).astype(np.float64), axis=0) * self.astd[:18] + self.amean[:18]
        return out

    def full(self):
        """True once every band has all its plans (50 steps after the start or a reset)."""
        return len(self.chunks) == self.num_queries


class ArmLimiter:
    """Keeps a candidate near the average, blends the switches, and caps the change from the last command. Angles in rad."""

    def __init__(self, limit_deg=2.0, cap_deg=2.0, blend=3):
        self.limit, self.cap, self.blend = np.deg2rad(limit_deg), np.deg2rad(cap_deg), int(blend)
        self.choice, self.count = AVERAGE, self.blend
        self.start = self.deviation = np.zeros(len(ARMS))
        self.sent = None                # arm part of the last command

    def apply(self, average, choice, candidate, lower=None, upper=None):
        """command (18,) = average with the arm moved towards the candidate; also (joints cut by the 2 deg limit, by the step cap,
        by the joint range) as bit masks over the 14 arm joints. The gripper columns are returned as given in `average`."""
        command = np.array(average, dtype=np.float64, copy=True)
        base = command[ARMS]
        raw = np.zeros(len(ARMS)) if choice == AVERAGE else np.asarray(candidate, dtype=np.float64)[ARMS] - base
        wanted = np.clip(raw, -self.limit, self.limit)
        if choice != self.choice:
            self.choice, self.start, self.count = choice, self.deviation, 0
        self.count = min(self.count + 1, self.blend)
        weight = self.count / self.blend
        self.deviation = weight * wanted + (1 - weight) * self.start    # convex: stays inside the limit
        arm = base + self.deviation
        ranged = np.zeros(len(ARMS), bool)
        if lower is not None:       # never push the average out of the joint range; an average outside it still raises in send()
            inside = np.clip(arm, np.minimum(lower[ARMS], base), np.maximum(upper[ARMS], base))
            ranged, arm = inside != arm, inside
        capped = np.zeros(len(ARMS), bool)
        if self.sent is not None:
            near = np.clip(arm, self.sent - self.cap, self.sent + self.cap)
            capped, arm = near != arm, near
        command[ARMS] = arm
        return command, tuple(int(sum(1 << i for i in np.flatnonzero(m))) for m in (wanted != raw, capped, ranged))

    def commit(self, command):
        self.sent = np.array(command, dtype=np.float64)[ARMS]


class Keys:
    """Single key presses from the terminal (no Enter). Ctrl-C keeps working."""

    def __init__(self, stream=None):
        self.stream = sys.stdin if stream is None else stream
        self.saved = None

    @property
    def usable(self):
        try:
            return self.stream.isatty()
        except (AttributeError, ValueError):
            return False

    def __enter__(self):
        if self.usable:
            import termios
            import tty
            self.saved = termios.tcgetattr(self.stream)
            tty.setcbreak(self.stream)
        return self

    def __exit__(self, *_):
        if self.saved is not None:
            import termios
            termios.tcsetattr(self.stream, termios.TCSADRAIN, self.saved)

    def poll(self):
        """All keys pressed since the last call, lower case."""
        if self.saved is None:
            return ''
        pressed = ''
        while select.select([self.stream], [], [], 0)[0]:
            got = os.read(self.stream.fileno(), 64)
            if not got:
                break
            pressed += got.decode(errors='ignore')
        return pressed.lower()


class Log:
    """selector.csv (one row per step) and chunks.f32 (one (queries, 216) float32 normalised plan per step, nan if there was none)."""

    COLUMNS = (['step', 'monotonic_s', 'block', 'block_step', 'scheduled', 'probability', 'eligible', 'executed', 'reason', 'policy_t',
                'blend', 'arm_limited', 'step_capped', 'range_limited', 'held', 'published', 'inference_ms', 'work_ms', 'last_log_ms'] +
               [f'avg_{i}' for i in range(18)] + [f'{n}_{i}' for n in NAMES for i in range(18)] +
               [f'selected_{i}' for i in range(18)] + [f'before_cap_{i}' for i in range(18)] + [f'command_{i}' for i in range(18)])

    def __init__(self, folder, queries):
        self.empty = np.full((queries, 216), np.nan, np.float32)
        self.file = (folder / STEP_FILE).open('x', newline='')
        self.chunks = (folder / CHUNK_FILE).open('xb')
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.COLUMNS)

    def write(self, row, chunk):
        self.writer.writerow(row)
        self.chunks.write((self.empty if chunk is None else np.ascontiguousarray(chunk, np.float32)).tobytes())
        self.file.flush()
        self.chunks.flush()

    def close(self):
        self.file.close()
        self.chunks.close()


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as file:
        for part in iter(lambda: file.read(1 << 22), b''):
            sha.update(part)
    return sha.hexdigest()


def collect_steps(rospy, args, policy, obs, commands, keys=None):
    """The loop of rt_control_ACT_xela.run_steps with the block schedule, the limits, the keys and the extra log."""
    out = args.output
    if (out / 'inference.csv').exists():
        raise FileExistsError(f'{out} already holds a run; choose another --output')
    (out / 'inputs').mkdir(parents=True, exist_ok=True)
    schedule = Schedule(args.selector_seed, args.steps, args.segment_steps, args.vary_prob)
    (out / 'run.json').write_text(json.dumps(
        {'started': datetime.now().isoformat(timespec='seconds'), 'controller': Path(__file__).name,
         **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=2))
    (out / SCHEDULE_FILE).write_text(json.dumps(
        {'seed': schedule.seed, 'segment_steps': schedule.segment, 'vary_prob': schedule.probability, 'bands': BANDS,
         'blocks': schedule.blocks, 'ckpt_sha256': CKPT_SHA256, 'chunk_shape': [policy.num_queries, 216], 'chunk_dtype': 'float32',
         'action_mean': list(map(float, policy.amean)), 'action_std': list(map(float, policy.astd))}, indent=1))
    rate = rospy.Rate(args.control_freq)
    filters = xela.StateFilter()
    limiter = ArmLimiter(args.arm_limit_deg, args.step_cap_deg, args.blend_steps)
    grippers = xela.BinaryGrippers(args.binary_gripper_close_below, args.binary_gripper_open_above, steps=args.binary_gripper_steps)
    lower, upper = (None, None) if commands is None else (commands.lower, commands.upper)
    step, last_image, last_step_at, faults, log_ms = 0, None, None, 0, 0.0
    sent = None                     # last full command (18,)
    aborted, eligible = {}, {}      # block -> reason it was given up; block -> all candidates there at its first step
    latched = False                 # key a
    shown = AVERAGE

    def give_up(reason):
        aborted.setdefault(step // schedule.segment, reason)

    rospy.loginfo(f'Selector collection, seed {schedule.seed}: {sum(b != AVERAGE for b in schedule.blocks)} of {len(schedule.blocks)} '
                  f'blocks varied. {"EXECUTE" if commands is not None else "Dry run, nothing is published"}. '
                  'Keys: a = average for the rest of the run, q = stop. The emergency stop is on the robot side.')
    if keys is None:
        keys = Keys()
    log = Log(out, policy.num_queries)
    try:
        with keys, (out / 'inference.csv').open('x', newline='') as file, (out / 'raw_state.csv').open('x', newline='') as raw_file:
            writer, raw_writer = csv.writer(file), csv.writer(raw_file)
            raw_writer.writerow(['step', 'image_monotonic_s'] + [f'angle_{i}' for i in range(18)] +
                                [f'torque_{i}' for i in range(18)] + [f'tactile_{i}' for i in range(180)])
            writer.writerow(['step', 'image_monotonic_s', 'chunk_offset', 'published'] + [f'observed_{i}' for i in range(216)] +
                            [f'predicted_{i}' for i in range(216)] + list(xela.JOINT_NAMES))
            while not rospy.is_shutdown() and step < args.steps:
                pressed = keys.poll()
                if 'q' in pressed:
                    rospy.logwarn(f'Stopped by key at step {step}')
                    break
                if 'a' in pressed and not latched:
                    latched = True
                    rospy.logwarn(f'Average for the rest of the run, from step {step}')
                now = time.monotonic()
                if last_image is not None and now - last_image > args.max_age:
                    policy.reset()          # as run_steps; varied blocks wait until 50 new plans exist
                    filters = xela.StateFilter()
                    last_image = None
                    give_up('reset')
                frame, waiting = obs.snapshot(now, args.max_age, last_image)
                if frame is None:           # nothing is sent, as in run_steps
                    if waiting != 'no new right camera frame':
                        give_up('input')
                    rospy.logwarn_throttle(5, f'Waiting for inputs: {waiting}')
                    rate.sleep()
                    continue
                last_image, oldest, rgb, angles, torque, touch = frame
                state = filters.observe(angles, torque, touch)
                raw_writer.writerow([-1 if state is None else step, last_image, *angles, *torque, *touch])
                raw_file.flush()
                if state is None:
                    rate.sleep()
                    continue
                if last_step_at is not None and now - last_step_at > GAP_LIMIT:
                    give_up('gap')
                last_step_at = now
                block, position, scheduled, probability = schedule.at(step)

                started, fault = time.monotonic(), ''
                offset, prediction, candidates, chunk = -1, np.full(216, np.nan), np.full((len(NAMES), 18), np.nan), None
                try:
                    offset, prediction = policy.step(rgb, state, step)
                    candidates, chunk = policy.candidates(), policy.chunks[-1][1]
                except ValueError as error:
                    fault = 'nonfinite'
                    rospy.logwarn(f'Step {step}: {error}; the last command is held')
                inferred = time.monotonic()
                if inferred - oldest > args.max_age:
                    fault = fault or 'late'
                    rospy.logwarn(f'Step {step}: observation {inferred - oldest:.2f} s old; the last command is held')
                if block not in eligible:
                    eligible[block] = position == 0 and policy.full()
                if fault:
                    give_up(fault)
                choice = scheduled
                if scheduled != AVERAGE and (latched or block in aborted or not eligible[block]):
                    choice = AVERAGE
                reason = fault or ('key' if latched else aborted.get(block, '' if eligible[block] else 'plans'))

                masks = (0, 0, 0)
                if fault:
                    faults += 1
                    selected = before = np.full(18, np.nan)
                    target = sent
                else:
                    faults = 0
                    average = prediction[:18]
                    selected = average if choice == AVERAGE else candidates[NAMES.index(choice)]
                    before = np.array(average, dtype=np.float64, copy=True)
                    before[WIDTHS] = selected[WIDTHS]
                    target, masks = limiter.apply(before, choice, selected, lower, upper)
                    before[ARMS] = before[ARMS] + limiter.deviation
                    target, switched = grippers.apply(target, state)
                    for side, closed in switched:
                        rospy.loginfo(f'{side} gripper {"closes" if closed else "opens"} at step {step} ({choice})')
                    if sent is None:
                        first = np.rad2deg(np.abs(target[ARMS] - state[ARMS]).max())
                        if first > FIRST_LIMIT_DEG:
                            raise RuntimeError(f'First command is {first:.1f} deg from the measured pose (limit {FIRST_LIMIT_DEG}); nothing was sent')
                if target is not None:
                    if commands is not None:
                        target = commands.send(target)
                    sent = target
                    limiter.commit(target)
                worked = time.monotonic()
                if choice != shown:
                    rospy.loginfo(f'step {step}: {choice}')
                    shown = choice

                published = commands is not None and target is not None
                command = [None] * 18 if target is None else list(target)
                writer.writerow([step, last_image, offset, published, *state, *prediction, *(command if published else [None] * 18)])
                file.flush()
                log.write([step, now, block, position, scheduled, probability, int(eligible[block]), choice, reason, policy.time - 1,
                           limiter.count / limiter.blend, *masks, int(bool(fault)), int(published), 1000 * (inferred - started),
                           1000 * (worked - now), log_ms, *prediction[:18], *candidates.ravel(), *selected, *before, *command], chunk)
                Image.fromarray(np.asarray(Image.fromarray(rgb).resize((320, 240), Image.BILINEAR))).save(out / 'inputs' / f'{step:06d}.png')
                log_ms = 1000 * (time.monotonic() - worked)
                step += 1
                if faults >= FAULT_LIMIT:
                    raise RuntimeError(f'{faults} steps in a row without a usable prediction; stopped')
                rate.sleep()
    finally:
        log.close()
    rospy.loginfo(f'{step} steps written to {out}')


def parse_args(argv=None):
    parser = xela.controller_parser(__doc__)
    xela.add_binary_gripper_options(parser)
    group = parser.add_argument_group('selector collection')
    group.add_argument('--selector-seed', type=int, required=True, help='Seed of the block schedule (table in the document)')
    group.add_argument('--vary-prob', type=float, default=0.3, help='Probability that a block is varied; 0 = average only')
    group.add_argument('--segment-steps', type=int, default=10)
    group.add_argument('--blend-steps', type=int, default=3)
    group.add_argument('--arm-limit-deg', type=float, default=2.0, help='Per joint, from the average; at most 2')
    group.add_argument('--step-cap-deg', type=float, default=2.0, help='Per joint and step; at most 2 (recorded average-only ④ runs: up to 1.95)')
    parser.set_defaults(temporal_agg=True, binary_gripper=True, save_inputs=True)
    args = xela.parse_args(argv, parser=parser)
    if (args.temporal_agg_weight, args.temporal_agg_steps, args.gripper_agg_weight, args.control_freq) != (0.01, 1, None, 10.0):
        parser.error('the base is fixed: --temporal-agg-weight 0.01, --temporal-agg-steps 1, 10 Hz, no --gripper-agg-weight')
    if (args.binary_gripper_close_below, args.binary_gripper_open_above, args.binary_gripper_steps) != (0.025, 0.035, 3):
        parser.error('the base is fixed: binary gripper 0.025 / 0.035 m, 3 steps')
    if not 0 <= args.vary_prob <= 1 or args.segment_steps < args.blend_steps or args.blend_steps < 1 or args.selector_seed < 0:
        parser.error('need 0 <= --vary-prob <= 1, 1 <= --blend-steps <= --segment-steps, --selector-seed >= 0')
    if not 0 < args.arm_limit_deg <= 2 or not 0 < args.step_cap_deg <= 2:
        parser.error('--arm-limit-deg and --step-cap-deg must be in (0, 2]')
    if args.steps != int(args.steps) or args.max_age > 0.5:
        parser.error('--max-age may not be raised above 0.5')
    return args


def main():
    args = parse_args()
    if args.execute and not Keys().usable:
        sys.exit('--execute needs an interactive terminal: the keys a and q would not work')
    if digest(args.ckpt_path) != CKPT_SHA256:
        sys.exit(f'{args.ckpt_path} is not ④ (sha256 differs)')
    import rospy
    rospy.init_node('rt_control_act_collect', anonymous=True)
    device = 'cpu' if args.device < 0 else f'cuda:{args.device}'
    policy = CandidatePolicy(args.ckpt_path, device, 1, True, args.temporal_agg_weight, 1)
    if policy.num_queries != 50:
        sys.exit('expected 50 queries')
    first, steady = policy.warmup()
    rospy.loginfo(f'ACT forward warmup on {device}: first {first:.2f}s, next {steady:.2f}s')
    xela.run_controller(rospy, args, policy, collect_steps)


if __name__ == '__main__':
    main()
