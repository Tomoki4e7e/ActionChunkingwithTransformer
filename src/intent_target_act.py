"""Model ⑭: ④ (plain ACT; MODALITY_SPLIT=none, the default since 2026-12-23 17:10) with one change (MODALITY_SPLIT=hand gives ⑬ + intent): the gripper TARGETS are the open/close intent instead of the
observed width. The state inputs (observation) keep the observed width; arm, torque and tactile targets are unchanged.

Intent of one gripper (analysis/modality_gate/README, cause check iii): every crossing of 25 mm by the recorded width is a closing
(downwards) or opening (upwards) motion; its onset is the last step before the crossing where the width moved by less than 0.5 mm per
step (searched back at most 40 steps). Intent = 0.05 m (open) until the onset of a closing, 0 m from it until the onset of the next
opening, and so on; it starts at the episode's first state. Mimic finger channel = half of it, as recorded. The rule has no fitted
parameter; it is applied per episode to the episode's own widths (train, and test for the validation loss). Normalization: ⑬'s
action statistics (from the observed widths, unchanged), so the inputs are normalized exactly as in ⑬.

How: EpisodicDataset.__getitem__ is wrapped. The wrapper reads the random start the original will draw (same NumPy draw, the
generator state restored), calls the original, and overwrites the 4 gripper channels (7, 8, 16, 17) of the normalized action chunk
with the intent. Every other target and the whole random-number stream are those of ⑬. Same arguments as imitate_episodes.py.
Writes intent_target.json beside the checkpoints (plus modality_split.json only with MODALITY_SPLIT=hand). Only epoch 16000, last and best are saved."""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRIP = {7: 8, 16: 17}       # width channel -> mimic finger channel
OPEN_W, THRESH, STILL, BACK = .05, .025, .0005, 40


def onsets(w):
    """[(step, 'close' | 'open')] of one width trace."""
    w = np.asarray(w, np.float64); dw, out = np.diff(w), []
    for sign in (-1, 1):
        cross = np.flatnonzero((sign * (w[1:] - THRESH) > 0) & (sign * (w[:-1] - THRESH) <= 0)) + 1
        for x in cross:
            t = x - 1
            while t > 0 and sign * dw[t - 1] > STILL and x - t < BACK:
                t -= 1
            out.append((int(t), 'close' if sign < 0 else 'open'))
    return sorted(out)


def intent_trace(w):
    v = np.full(len(w), OPEN_W if w[0] > THRESH else 0.)
    for t, kind in onsets(w):
        v[t:] = 0. if kind == 'close' else OPEN_W
    return v


def intent_targets(joints, lengths):
    """(episodes, T, 216) states -> (episodes, T, 4) intent of channels 7, 8, 16, 17 (padding: last value)."""
    out = np.zeros((*joints.shape[:2], 4), np.float32)
    for i, n in enumerate(lengths):
        for k, (w, m) in enumerate(GRIP.items()):
            v = intent_trace(np.asarray(joints[i, :n, w]))
            out[i, :n, 2 * k], out[i, :n, 2 * k + 1] = v, v / 2
            out[i, n:, 2 * k], out[i, n:, 2 * k + 1] = v[-1], v[-1] / 2
    return out


def patch_dataset():
    import torch, utils
    cls = utils.EpisodicDataset
    if getattr(cls, '_intent_patched', False):
        return
    plain_init, plain_get = cls.__init__, cls.__getitem__
    ch = [7, 8, 16, 17]

    def init(self, *a, **k):
        plain_init(self, *a, **k)
        self.intent = intent_targets(self.joints, self.lengths)

    def getitem(self, index):
        state = np.random.get_state(); start = np.random.randint(self.lengths[index] - 1); np.random.set_state(state)
        sample = plain_get(self, index)
        actions = sample[2]; n = int((~sample[3]).sum())
        tgt = self.intent[index, start + 1:start + 1 + n]
        mean, std = self.norm_stats['action_mean'][ch], self.norm_stats['action_std'][ch]
        actions[:n, ch] = torch.from_numpy(((tgt - mean) / std).astype(np.float32))
        return sample

    cls.__init__, cls.__getitem__, cls._intent_patched = init, getitem, True


if __name__ == '__main__':
    sys.path[:0] = [str(ROOT / 'src')]
    import torch, imitate_episodes
    from goal_act import keep_few_checkpoints
    from modality_split_act import make_split_policy
    patch_dataset()
    split = os.environ.get('MODALITY_SPLIT', 'none')
    plain_make = imitate_episodes.make_policy

    def make(cls, config):
        if cls != 'ACT':
            return plain_make(cls, config)
        if config.get('ckpt_dir'):
            Path(config['ckpt_dir'], 'intent_target.json').write_text(json.dumps(dict(channels=[7, 8, 16, 17], open_w=OPEN_W, threshold=THRESH, still=STILL, back=BACK, base='④' if split == 'none' else split)))
        return plain_make(cls, config) if split == 'none' else make_split_policy(config, split)

    imitate_episodes.make_policy = make
    torch.save = keep_few_checkpoints()
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
