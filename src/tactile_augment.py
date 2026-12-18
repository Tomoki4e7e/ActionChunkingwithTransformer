"""Tactile contact-strength augmentation (docs/rgb_aug_progress.md §7.12).

Why: on the real robot the right arm plans a short regrasp reach because the left grasp "feels" different
from the demonstrations (offline swap test, §7.12). How strongly and where on the pad a gripper touches a
garment depends on the material, its thickness, the body under it and how deep the fingers get; none of
that should decide where the other arm goes. The ranges come from measurements
(src/tactile_alignment.py), not from the sock:

  gain       per gripper, log-uniform: scales the contact (tactile - episode baseline). Default 0.3-1.6 =
             real held left grasps (10th percentile 0.28, 90th 1.56 of the median demo contact). The lower end
             stays above missed grasps (90th percentile 0.25), so "holding" and "missed" stay apart.
  taxel_sd   per taxel (x, y, z together), log-normal gain with this sd, renormalised to keep the contact
             norm: changes WHERE on the pad the contact is. 1.0 brings the demo contact pattern's cosine to the
             demo mean direction from 0.66 to 0.52 (real held grasps 0.53).
  offset     per channel, Gaussian offset with offset_scale x the spread of the episode baselines over the
             train episodes (sensor drift between days; real baselines are within ~3 such sds, p95).

`right` (optional, another TactileAugmentConfig) replaces gain / taxel_sd / offset_scale for the right gripper only
(its p is unused): e.g. the left keeps the full augmentation (the right-arm reach depends on the left grasp feel) while
the right keeps only the baseline offset, which does not blur an empty close against a sock grasp
(output/residual_probe_pilot/aug_separability.txt: taxel_sd breaks the empty-close pattern, gain 0.3 shrinks a grasp to
the size of an empty close).

One draw per sample is applied to the observed state and to every action step of the chunk, so the target
tactile stays consistent with the input and the arm targets are unchanged: the policy learns that the
contact strength and footprint do not change the arm motion. Train split only.
"""
from dataclasses import dataclass

import numpy as np

TACTILE_START = 36           # 216-d state: 18 angles, 18 torques, 180 tactile
TAXELS = 30                  # per XELA sensor, channels ordered t00_x, t00_y, t00_z, t01_x, ...
GRIPPERS = (slice(36, 126), slice(126, 216))   # can0 = right gripper, can1 = left gripper
BASELINE_FRAMES = 5          # episode start: grippers open, no contact


@dataclass
class TactileAugmentConfig:
    p: float = 0.8              # Probability that a sample is augmented at all.
    gain: tuple = (0.3, 1.6)    # Log-uniform contact gain per gripper.
    taxel_sd: float = 1.0       # Sd of the per-taxel log gain (footprint change); 0 = off.
    offset_scale: float = 1.5   # Baseline offset sd in units of the train baseline spread; 0 = off.
    right: object = None        # Optional TactileAugmentConfig for the right gripper (can0); None = same as left.


FIELDS = ('p', 'gain', 'taxel_sd', 'offset_scale')


def parse_tactile_aug(text):
    """'default' or 'p=0.8,gain=0.3:1.6,taxel_sd=1.0,offset_scale=1.5' -> TactileAugmentConfig."""
    from dataclasses import replace
    config = TactileAugmentConfig()
    if text in (None, '', 'default'):
        return config
    values = {}
    for item in filter(None, (part.strip() for part in text.split(','))):
        key, _, value = item.partition('=')
        key = key.strip()
        if key not in FIELDS or not value:
            raise ValueError(f'--tactile_aug: expected key=value with key in {FIELDS}, got {item!r}')
        numbers = tuple(float(v) for v in value.split(':'))
        if key == 'gain':
            if len(numbers) != 2 or not 0 < numbers[0] <= numbers[1]:
                raise ValueError(f'--tactile_aug: gain needs 0 < low <= high as a:b, got {value!r}')
            values[key] = numbers
        else:
            if len(numbers) != 1 or numbers[0] < 0 or (key == 'p' and numbers[0] > 1):
                raise ValueError(f'--tactile_aug: bad {key}={value!r}')
            values[key] = numbers[0]
    return replace(config, **values)


def episode_baselines(states, lengths):
    """(episodes, 216) mean of the first frames of each episode (raw units)."""
    return np.stack([np.asarray(states[i, :min(BASELINE_FRAMES, n)], dtype=np.float64).mean(0)
                     for i, n in enumerate(lengths)]).astype(np.float32)


def augment_tactile(rows, baseline, offset_sd, config, rng=np.random):
    """rows: (T, 216) raw states (observation + action steps), baseline: (216,), offset_sd: (216,) or None.
    Returns augmented float32 copy; only channels 36-215 change."""
    out = np.array(rows, dtype=np.float64, copy=True)   # float64: contact is small against a ~34000 baseline
    if rng.random_sample() >= config.p:
        return out.astype(np.float32)
    for sl in GRIPPERS:
        side = config.right if (sl is GRIPPERS[0] and config.right is not None) else config
        log_low, log_high = np.log(side.gain)
        base = np.asarray(baseline[sl], dtype=np.float64)
        dev = (out[:, sl] - base).reshape(len(out), TAXELS, 3)
        gain = np.exp(rng.uniform(log_low, log_high))
        if side.taxel_sd > 0:
            taxel = np.exp(rng.normal(0.0, side.taxel_sd, TAXELS))
            # Keep the contact norm (energy-weighted over the chunk): the footprint moves, the strength is `gain`.
            energy = np.square(dev).sum(axis=(0, 2))
            if energy.sum() > 0:
                taxel /= np.sqrt((energy * taxel ** 2).sum() / energy.sum())
            dev = dev * taxel[None, :, None]
        out[:, sl] = base + gain * dev.reshape(len(out), -1)
        if side.offset_scale > 0 and offset_sd is not None:
            out[:, sl] += rng.normal(0.0, 1.0, sl.stop - sl.start) * side.offset_scale * offset_sd[sl]
    return out.astype(np.float32)
