"""Scene-shift augmentation: move the person and the garment, and relabel the arm targets (docs/rgb_aug_progress.md §7.13).

Why: on the real robot the right gripper follows the garment opening with the right slope but closes a
constant 6-12 px below it (docs/real_robot_tacaug.md §6). The demonstrations only show the garment at a few
placements, so where the arm goes is also tied to other cues that go with each placement (the other arm,
the garment's shape, the time). Image-only augmentation cannot fix that: a whole-image shift keeps the
gripper-garment relation and teaches the policy to ignore position, and noise on the joint sequence keeps
the target fixed relative to the robot. Here the relation itself is varied, consistently in image and labels:

  * image   the person (body mask) and the garment, plus any arm that is holding the garment, are moved by
            (dx, dy) px. Free arms and the robot's own body stay; free arms stay in front. Uncovered robot
            body is filled with its mean appearance (scene_shift_fit.py), other background is inpainted; the body is extended across the image border (border replicate).
  * labels  a holding arm moved with the scene: its observed joints and all its targets change by K @ (dx, dy).
            A free arm must still reach the same point of the garment: its targets change by K @ (dx, dy)
            ramped linearly from 0 now to the full change at the frame where that gripper next closes.
  * masks   garment, body, gripper and robot masks are moved the same way, so the auxiliary losses agree.

K (per arm, joint change per image shift) is fitted from the demonstrations by src/scene_shift_fit.py
(no robot model or calibration). Only phases where some arm is still to grasp are augmented: after all
grippers hold, or when a free gripper is about to close (min_lead frames), the sample is left unchanged.
Nothing in it refers to a sock or a foot: it needs a body mask, a garment mask, robot/gripper masks and the
gripper widths, which every human-garment task in this pipeline has. The shift range is sized from the
measured placement spread (real-robot runs against the demonstrations), as camgeom and tacaug are.
"""
from dataclasses import dataclass, replace
import os

import cv2
import numpy as np

ARMS = {'left': (slice(0, 7), 7), 'right': (slice(9, 16), 16)}   # joint slice, gripper width index


@dataclass
class SceneShiftConfig:
    fit: str = ''           # scene_shift_fit.npz; '' = <dataset_dir>/scene_shift_fit.npz
    p: float = 0.5          # Probability that an eligible sample is shifted.
    dx: float = -1.0        # Max |shift| in px (uniform in [-dx, dx]); < 0 = the fit's suggested_shift.
    dy: float = -1.0
    min_lead: int = 10      # Skip when a free gripper closes within this many frames (label would jump).
    margin: int = 3         # px; dilation of the moved region (mask edges, shadows).
    inpaint_radius: int = 5


FIELDS = ('fit', 'p', 'dx', 'dy', 'min_lead', 'margin', 'inpaint_radius')


def parse_scene_shift(text):
    """'default' or 'fit=path,p=0.5,dx=6,dy=23,min_lead=10' -> SceneShiftConfig."""
    config = SceneShiftConfig()
    if text in (None, '', 'default'):
        return config
    for item in text.split(','):
        key, _, value = item.partition('=')
        key = key.strip()
        if key not in FIELDS or not value:
            raise ValueError(f'--scene_shift: expected key=value with key in {FIELDS}, got {item!r}')
        kind = type(getattr(config, key))
        try:
            config = replace(config, **{key: kind(value)})
        except ValueError:
            raise ValueError(f'--scene_shift: bad {key}={value!r}') from None
    if not 0 <= config.p <= 1 or config.min_lead < 1 or config.margin < 0:
        raise ValueError(f'--scene_shift: need 0 <= p <= 1, min_lead >= 1, margin >= 0, got {config}')
    return config


def _dilate(mask, radius):
    if radius <= 0:
        return mask
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0


def _shift(array, matrix, nearest):
    height, width = array.shape[:2]
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(array, matrix, (width, height), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def split_arms(arms, gripper):
    """Moving robot pixels (robot minus its static body) and gripper pixels -> {'left': mask, 'right': mask}.

    Connected parts are assigned to the image side of their centroid (the left arm enters from the left);
    a part that spans the image centre is split at the centre."""
    union = (arms | gripper).astype(np.uint8)
    width = union.shape[1]
    count, labels, stats, centers = cv2.connectedComponentsWithStats(union, connectivity=8)
    left = np.zeros(union.shape, bool)
    columns = np.arange(width)[None, :]
    for i in range(1, count):
        part = labels == i
        x0, x1 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]
        if x0 < width * 0.25 and x1 > width * 0.75:
            left |= part & (columns < width / 2)
        elif centers[i][0] < width / 2:
            left |= part
    return {'left': left, 'right': union.astype(bool) & ~left}


class SceneShift:
    def __init__(self, config, dataset_dir=None):
        path = config.fit or os.path.join(dataset_dir or '', 'scene_shift_fit.npz')
        if not os.path.isfile(path):
            raise FileNotFoundError(f'--scene_shift: {path} not found; run src/scene_shift_fit.py first')
        fit = np.load(path)
        self.K = {arm: fit[f'K_{arm}'].astype(np.float64) for arm in ARMS}
        self.static = fit['static_robot'].astype(bool)
        self.body_plate = fit['body_plate']
        self.threshold = float(fit['close_threshold'])
        suggested = fit['suggested_shift']
        self.range = (config.dx if config.dx >= 0 else float(suggested[0]),
                      config.dy if config.dy >= 0 else float(suggested[1]))
        self.config = replace(config, fit=path, dx=self.range[0], dy=self.range[1])

    def plan(self, states, start, rng=np.random):
        """Decide whether to shift the sample at `start` of an episode (states: (T, D) raw).

        Returns None, or (shift (dx, dy), holding arms, {free arm: frames until it closes})."""
        cfg = self.config
        observed = states[start]
        holding = [arm for arm, (_, grip) in ARMS.items() if observed[grip] < self.threshold]
        free = {}
        for arm, (_, grip) in ARMS.items():
            if arm in holding:
                continue
            closed = np.nonzero(states[start + 1:, grip] < self.threshold)[0]
            if not len(closed) or closed[0] + 1 < cfg.min_lead:
                return None             # never grasps again, or about to close: no consistent label
            free[arm] = int(closed[0]) + 1
        if not free or rng.random_sample() >= cfg.p:
            return None
        shift = np.array([rng.uniform(-self.range[0], self.range[0]), rng.uniform(-self.range[1], self.range[1])])
        return shift, holding, free

    def relabel(self, observed, actions, shift, holding, free):
        """Arm joints: holding arms move with the scene; free arms ramp to the shifted grasp. Copies."""
        observed, actions = observed.copy(), actions.copy()
        steps = np.arange(1, len(actions) + 1)
        for arm, (joints, _) in ARMS.items():
            delta = self.K[arm] @ shift
            if arm in holding:
                observed[joints] += delta
                actions[:, joints] += delta
            elif arm in free:
                ramp = np.minimum(1.0, steps / free[arm])
                actions[:, joints] += ramp[:, None] * delta
        return observed, actions

    def edit(self, image, masks, shift, holding):
        """image (H, W, 3) uint8; masks: dict of (H, W) bool with garment, body, robot, gripper.
        Returns the edited image and masks (new arrays)."""
        cfg = self.config
        robot, gripper = masks['robot'], masks['gripper']
        arms = split_arms(robot & ~self.static, gripper)
        carried = np.zeros_like(robot)
        for arm in holding:
            carried |= arms[arm]
        free = (arms['left'] | arms['right']) & ~carried
        moving = (masks['garment'] | masks['body'] | carried) & ~free
        region = _dilate(moving, cfg.margin) & ~free & (moving | ~self.static)

        layer = image
        hidden = _dilate(moving, cfg.margin + 1) & free   # garment behind a free gripper: fill before moving
        if hidden.any():
            layer = cv2.inpaint(image, hidden.astype(np.uint8), cfg.inpaint_radius, cv2.INPAINT_TELEA)
        plate = cv2.inpaint(image, region.astype(np.uint8), cfg.inpaint_radius, cv2.INPAINT_TELEA)
        body = region & self.static        # the robot's body behind the garment: its mean appearance
        plate[body] = self.body_plate[body]

        matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        moved_layer = _shift(layer, matrix, nearest=False)

        def move(mask):
            return _shift(mask.astype(np.uint8), matrix, nearest=True) > 0

        moved_region = move(region)
        out = np.where(moved_region[..., None], moved_layer, plate)
        out = np.where(free[..., None], image, out)

        new = dict(masks)
        for key in ('garment', 'body'):
            new[key] = move(masks[key]) & ~free
        new['gripper'] = (gripper & ~carried) | (move(gripper & carried) & ~free)
        new['robot'] = (robot & ~carried & ~(moved_region & ~free)) | (move(robot & carried) & ~free)
        for key in masks:
            if key not in new:
                new[key] = masks[key]
        return np.ascontiguousarray(out), new
