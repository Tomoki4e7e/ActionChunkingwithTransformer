"""Arm commands while a gripper reaches again after closing on nothing (plan: analysis/jepa_rereach/README.md).

Three conditions share the gripper rule and the normal arm control (ChunkPolicy, unchanged):
  current  A: the arm command of ChunkPolicy, always
  latest   B: during a re-reach, the arm follows the newest chunk only
  jepa     C: during a re-reach, the newest chunk plus at most rho of older chunks, by how well each older chunk
              predicted the picture seen now (src/jepa_reach.py)

A re-reach is a state of one hand. It starts when a close has too little contact for its gripper width, survives the
reopening, ends when a later close has contact, and restarts with an empty history when that close is empty again.
Only numpy here: no torch, no ROS."""
from dataclasses import dataclass, field

import numpy as np

MODES = ('current', 'latest', 'jepa')
SIDES = {'left': dict(width=7, touch=slice(126, 216), arm=slice(0, 7)),
         'right': dict(width=16, touch=slice(36, 126), arm=slice(9, 16))}


class ContactModel:
    """Contact expected from the gripper width in successful demos, minus the measured contact (src/fit_contact_width.py).

    Contact = RMS over the 90 taxels of (touch - open-hand baseline) / training SD, after the checkpoint's own
    empty-close pattern removal, so that finger on finger is not read as contact."""

    def __init__(self, path, touch_std, empty_pattern=None):
        with np.load(path) as z:
            self.grid = z['width_grid']
            self.table = {side: z[f'{side}_expected'] for side in SIDES}
            self.miss_above = {side: float(z[f'{side}_miss_above']) for side in SIDES}
            self.grasp_below = {side: float(z[f'{side}_grasp_below']) for side in SIDES}
        for side in SIDES:
            if not self.grasp_below[side] <= self.miss_above[side]:
                raise ValueError(f'{path}: {side} grasp threshold above the miss threshold')
        self.std, self.pattern = np.asarray(touch_std, float), empty_pattern

    def touch(self, state):
        return np.asarray(state if self.pattern is None else self.pattern.apply(state), dtype=np.float64)

    def strength(self, touch, baseline, side):
        i = SIDES[side]['touch']
        return np.sqrt((((touch[..., i] - baseline) / self.std[i]) ** 2).mean(-1))

    def shortage(self, touch, baseline, side):
        """Positive: less contact than successful grasps of this width. A stronger contact is negative, never a miss."""
        return np.interp(touch[..., SIDES[side]['width']], self.grid, self.table[side]) - self.strength(touch, baseline, side)


@dataclass
class HandState:
    """Miss detection and re-reach state of one hand, one call of observe() per control step."""
    miss_above: float
    grasp_below: float
    close_below: float = .025
    open_above: float = .035
    settle: int = 3         # steps after the close before the contact is judged (the fingers are still moving)
    confirm: int = 3        # consecutive steps needed for either decision
    window: int = 20        # a normal close is judged only this long; later losses are slips, not misses
    active: bool = False
    since: int = -1         # step of the current history start (last miss)
    reopened: bool = False
    misses: int = 0
    closed_at: int = None
    decision: str = None    # of the present close: None, 'miss' or 'grasp'
    runs: dict = field(default_factory=lambda: dict(miss=0, grasp=0))

    def observe(self, t, width, shortage):
        """-> None, 'miss' (start or restart, the older plans are to be dropped) or 'grasp' (back to normal control)"""
        if width >= self.close_below:
            self.closed_at = self.decision = None
            self.runs = dict(miss=0, grasp=0)
            self.reopened |= self.active and width > self.open_above
            return None
        if self.closed_at is None:
            self.closed_at = t
        age = t - self.closed_at
        if age < self.settle or not np.isfinite(shortage) or self.decision == 'grasp':
            return None
        self.runs['miss'] = self.runs['miss'] + 1 if shortage > self.miss_above else 0
        self.runs['grasp'] = self.runs['grasp'] + 1 if shortage < self.grasp_below else 0
        if self.runs['grasp'] >= self.confirm:      # also when a contact comes late, after the miss of this close
            self.decision = 'grasp'
            if self.active:
                self.active, self.reopened = False, False
                return 'grasp'
        elif self.runs['miss'] >= self.confirm and self.decision is None and (self.active or age <= self.window):
            self.decision = 'miss'
            self.active, self.since, self.reopened = True, t, False
            self.misses += 1
            return 'miss'
        return None


def mix_weights(errors, rho):
    """Weights of the older candidates and of the newest one from normalised errors e >= 0 (nan or inf = not usable).

    r = exp(-e), total for the older ones m = rho max(r), each m r_i / sum(r), newest 1 - m >= 1 - rho > .5"""
    if not 0 <= rho < .5:
        raise ValueError('rho must be in [0, .5)')
    e = np.asarray(errors, dtype=np.float64)
    if (e < 0).any():
        raise ValueError('normalised errors must not be negative')
    r = np.where(np.isfinite(e), np.exp(-np.where(np.isfinite(e), e, 0)), 0.)
    if not r.any():
        return np.zeros(len(e)), 1.
    m = rho * r.max()
    return m * r / r.sum(), 1 - m


class RereachArms:
    """Replaces the arm command of a hand in a re-reach. step() gets every chunk (action units) and the command of A."""

    def __init__(self, mode, contact, scorer=None, rho=.3, blend=10, max_age=49, baseline_steps=20, step_cap=None,
                 close_below=.025, open_above=.035, **detector):
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        if mode == 'jepa' and scorer is None:
            raise ValueError('mode jepa needs a scorer')
        if blend < 1 or max_age < 1:
            raise ValueError('blend and max_age must be at least 1')
        if step_cap is not None and not step_cap > 0:
            raise ValueError('step_cap must be positive')
        mix_weights([], rho)
        self.step_cap = step_cap        # rad per step and joint, from the first changed command until A is caught up again
        self.mode, self.contact, self.scorer = mode, contact, scorer
        self.rho, self.blend, self.max_age, self.baseline_steps = rho, blend, max_age, baseline_steps
        self.options = dict(close_below=close_below, open_above=open_above, **detector)
        self.end_trial()

    def reset(self):
        """After a gap in the inputs: forget the plans and the re-reach, keep the open-hand touch baseline."""
        self.hands = {s: HandState(self.contact.miss_above[s], self.contact.grasp_below[s], **self.options) for s in SIDES}
        self.ramp = dict.fromkeys(SIDES, 0)         # steps of the change-over: 0 = command of A, blend = command of B or C
        self.sent, self.behind = {}, set()          # last command per arm; arms still held back by step_cap
        self.held = {}                              # last B / C command, for the way back to A
        self.rejected = {s: set() for s in SIDES}
        if self.scorer is not None:
            self.scorer.reset()

    def end_trial(self):
        self.samples, self.baseline = {s: [] for s in SIDES}, {}
        self.reset()

    def _shortage(self, touch, side):
        if side not in self.baseline:
            if touch[SIDES[side]['width']] > self.options['open_above']:
                self.samples[side].append(touch[SIDES[side]['touch']].copy())
                if len(self.samples[side]) == self.baseline_steps:
                    self.baseline[side] = np.mean(self.samples[side], axis=0)
            return np.nan
        return float(self.contact.shortage(touch, self.baseline[side], side))

    def step(self, t, state, chunks, command, rgb=None):
        """t: step; chunks: [(query step, (n, >=16) planned joints)] oldest first, plan j of a chunk is for step query + j;
        command: A's action. -> (action, log per side)"""
        command = np.array(command, dtype=np.float64, copy=True)
        touch, log, active = self.contact.touch(state), {}, []
        for side, hand in self.hands.items():
            shortage = self._shortage(touch, side)
            event = hand.observe(t, float(state[SIDES[side]['width']]), shortage)
            if event == 'miss':
                self.rejected[side].clear()
            log[side] = dict(shortage=shortage, event=event, active=hand.active, reopened=hand.reopened,
                             misses=hand.misses, level=0., ages=[], errors=[], weights=[])
            if hand.active:
                active.append(side)
        if self.mode == 'jepa':     # pictures are encoded only during a re-reach; older ones belong to no candidate
            if active:
                self.scorer.observe(t, rgb, state)
            else:
                self.scorer.reset()
        for side, spec in SIDES.items():
            on, arm = side in active and self.mode != 'current', spec['arm']
            self.ramp[side] = min(max(self.ramp[side] + (1 if on else -1), 0), self.blend)
            level = self.ramp[side] / self.blend
            if on:
                self.held[side] = self._target(side, t, chunks, log[side])
            if level > 0:
                command[arm] = level * self.held[side] + (1 - level) * command[arm]
            if self.step_cap is not None and side in self.sent and (level > 0 or side in self.behind):
                wanted = command[arm].copy()
                command[arm] = np.clip(wanted, self.sent[side] - self.step_cap, self.sent[side] + self.step_cap)
                (self.behind.discard if np.array_equal(command[arm], wanted) else self.behind.add)(side)
            self.sent[side] = command[arm].copy()
            log[side]['level'] = level
        return command, log

    def _target(self, side, t, chunks, log):
        arm = SIDES[side]['arm']
        q, newest = chunks[-1]
        target = newest[t - q][arm]
        log.update(ages=[t - q], errors=[0.], weights=[1.])
        if self.mode != 'jepa':
            return np.array(target)
        old = [(s, c) for s, c in chunks[:-1] if s >= self.hands[side].since and 1 <= t - s <= min(self.max_age, len(c) - 1)
               and s not in self.rejected[side]]
        if not old:
            return np.array(target)
        errors, reject = self.scorer.errors(t, side, old)
        self.rejected[side].update(s for (s, _), r in zip(old, reject) if r)
        errors = np.where(reject, np.nan, errors)
        weights, last = mix_weights(errors, self.rho)
        plans = np.stack([c[t - s][arm] for s, c in old])
        log.update(ages=[t - s for s, _ in old] + [t - q], errors=[*errors, 0.], weights=[*weights, last])
        return last * target + weights @ plans
