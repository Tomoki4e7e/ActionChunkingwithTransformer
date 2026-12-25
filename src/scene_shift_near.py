"""Scene shift that also works right before a grasp (extension of scene_shift.py; analysis/reaim_design/v2/README.md).

scene_shift.py leaves a sample unchanged when a free gripper closes within 9 steps, so a policy never sees an open hand
next to a displaced garment. Here such samples are shifted as well: the free hand stays where it is (image, joints), the
person, the garment and a holding arm move, and the target is 'go to the shifted place, then grasp there':

  delay   the closing motion of the first free gripper starts o steps ahead (its width still open until then). The hand
          needs m = |shift| / speed steps (speed = 90th percentile of the demonstrated approach speed, px / step). If o < m,
          the whole future (both arms, both grippers, torque, touch) is delayed by m - o steps: the part more than `final`
          steps before the closing motion is stretched, the last `final` steps and all after it keep the recorded speed.
  arm     free arm: + K @ shift, growing linearly until its (delayed) closing motion starts. Linear, not eased in: a policy
          that replans every step executes the first steps of its plans, which must already move.
  touch   an open hand that already touches the garment in the recording (last `final` steps) no longer does after the shift:
          its touch input, and its touch targets until the last `final` steps, are taken from an earlier step of the
          same episode at which that hand was open and at least `final` + 4 steps away from closing.
  image   as scene_shift.py; with probability p_swing the lateral part grows from 0 at the image border where the body enters
          (top) to full at the garment's upper end, as when the limb swings instead of moving as a whole.
  range   lateral +-dx, vertical +-dy inside an ellipse.

No shift drawn (p) = the sample is untouched. No gripper rule at inference: only training targets change."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

try:
    from scene_shift import ARMS, SceneShift, SceneShiftConfig
    import scene_shift as base
except ImportError:
    from .scene_shift import ARMS, SceneShift, SceneShiftConfig
    from . import scene_shift as base

TOUCH = {'left': slice(126, 216), 'right': slice(36, 126)}


@dataclass
class NearShiftConfig(SceneShiftConfig):
    dx: float = 20.0
    speed_left: float = 1.4     # px / step, analysis/reaim_design/v2/out/design_stats.txt
    speed_right: float = 2.0
    final: int = 8              # Steps before the closing motion that keep the recorded timing (touch starts there).
    still: float = 0.0005       # m / step; the closing motion starts where the width stops being still.
    p_swing: float = 0.5
    horizon: int = 50           # Delayed targets are cut here.


class NearSceneShift(SceneShift):
    def __init__(self, config, dataset_dir=None):
        if not isinstance(config, NearShiftConfig):      # from --scene_shift: keep only what was set there
            config = NearShiftConfig(**{k: v for k, v in vars(config).items() if k != 'dx' or v >= 0})
        super().__init__(config, dataset_dir)
        self.speed = {'left': config.speed_left, 'right': config.speed_right}
        self.swing = False
        self.preprocess = lambda states: states   # state transform applied before relabel() sees the rows (empty-close pattern)

    def plan(self, states, start, rng=np.random):
        """None, or (shift, holding, timing). timing: 'onset' -> free arm -> steps
        until its closing motion starts, 'neutral' -> arm -> change of the touch input to a contact-free step (a change, so
        that an additive tactile augmentation of the rows is kept)."""
        cfg = self.config
        observed = states[start]
        holding = [arm for arm, (_, grip) in ARMS.items() if observed[grip] < self.threshold]
        onset, neutral = {}, {}
        for arm, (_, grip) in ARMS.items():
            if arm in holding:
                continue
            width = np.asarray(states[start:, grip], np.float64)
            closed = np.nonzero(width[1:] < self.threshold)[0]
            if not len(closed):
                return None                      # never grasps again: no goal to shift
            o = int(closed[0]) + 1
            while o > 0 and width[o - 1] - width[o] > cfg.still:
                o -= 1
            if o < 1:
                return None                      # already closing: too late to go elsewhere
            onset[arm] = o
            if o <= cfg.final:
                past = np.asarray(states[:start + 1, grip])
                shut = np.nonzero(past < self.threshold)[0]
                first = int(shut[-1]) + 3 if len(shut) else 0      # after the last release
                last = start + o - cfg.final - 4
                if last < first:
                    return None                  # no contact-free touch reading of this approach
                neutral[arm] = (max(first, last - 20), last + 1)
        if not onset or rng.random_sample() >= cfg.p:
            return None
        if states.shape[1] >= 216:
            now = self.preprocess(np.asarray(observed, np.float64))
            neutral = {arm: (self.preprocess(np.asarray(states[int(rng.randint(*span))], np.float64)) - now)[TOUCH[arm]]
                       for arm, span in neutral.items()}
        else:
            neutral = {arm: None for arm in neutral}
        angle, radius = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform())
        shift = np.array([self.range[0] * radius * np.cos(angle), self.range[1] * radius * np.sin(angle)])
        self.swing = bool(rng.random_sample() < cfg.p_swing)
        return shift, holding, dict(onset=onset, neutral=neutral)

    def delay(self, shift, onset):
        """Steps by which the future is delayed: the first free gripper may not close before its hand has arrived."""
        arm = min(onset, key=onset.get)
        return max(0, int(np.ceil(np.linalg.norm(shift) / self.speed[arm])) - onset[arm])

    def relabel(self, observed, actions, shift, holding, timing):
        cfg, onset, neutral = self.config, timing['onset'], timing['neutral']
        o, D = min(onset.values()), self.delay(shift, onset)
        observed, rows = observed.copy(), np.concatenate([observed[None], actions])
        steps = np.arange(1, min(cfg.horizon, len(actions) + D) + 1 if D else len(actions) + 1)
        c = min(o, cfg.final)
        if D:
            early = (o - c) / (o - c + D)        # clock before the last c steps; 0 = the recorded motion waits
            clock = np.where(steps <= o - c + D, steps * early, steps - D)
            low = np.floor(clock).astype(int)
            part = (clock - low)[:, None]
            out = (rows[low] * (1 - part) + rows[np.minimum(low + 1, len(rows) - 1)] * part).astype(actions.dtype)
        else:
            out = actions.copy()
        for arm, (joints, _) in ARMS.items():
            change = self.K[arm] @ shift
            if arm in holding:
                observed[joints] += change
                out[:, joints] += change
            else:
                out[:, joints] += np.minimum(1.0, steps / (onset[arm] + D))[:, None] * change
        for arm, row in neutral.items():
            if row is not None:
                row = observed[TOUCH[arm]] + row
                observed[TOUCH[arm]] = row
                out[steps <= onset[arm] + D - min(onset[arm], cfg.final), TOUCH[arm]] = row
        return observed, out

    def edit(self, image, masks, shift, holding):
        rows = np.nonzero((masks['garment']).any(1))[0]
        if not self.swing or not len(rows) or rows[0] < 5 or abs(shift[0]) < 1e-9:
            return super().edit(image, masks, shift, holding)
        weight = np.clip(np.arange(image.shape[0]) / rows[0], 0, 1).astype(np.float32)[:, None]
        original = base._shift

        def bend(array, matrix, nearest):
            h, w = array.shape[:2]
            x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            row = np.clip(y - matrix[1, 2], 0, h - 1)                     # source row decides how far it moves
            f = np.interp(row[:, 0], np.arange(h), weight[:, 0]).astype(np.float32)[:, None]
            return cv2.remap(array, x - f * matrix[0, 2], y - matrix[1, 2],
                             cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        base._shift = bend
        try:
            return super().edit(image, masks, shift, holding)
        finally:
            base._shift = original
