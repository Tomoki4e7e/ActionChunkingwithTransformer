"""Residual tactile encoder, one per gripper (docs/residual_tactile_encoder_design.md).

  force history (same side, 2 s) -> GRU -> mu, log sigma^2 of the 90 taxel channels        ForcePredictor
  tactile - mu over the last 1 s -> temporal convolutions -> 8-d unit vector h             EventEncoder
  pretraining only: FiLM(mu, h) -> tactile of the current frame                            EventEncoder.reconstruct

After CMP of ResTacVLA (arXiv 2607.03387) with the force history in place of the wrist camera. Switches:
  subtract=False   no subtraction: the event encoder sees the tactile itself and mu is 0 for the reconstruction
  codes=K          h is replaced by the nearest of K codes (cosine VQ, EMA updates, unused codes restarted); 0 = continuous

  direct=True      no CMP at all: a plain GRU regression (MSE, no sigma), and ACT gets the 90-d residual of the current frame

Inputs are smoothed 216-d states (18 angles, 18 external torques, 180 tactile). Everything here uses past frames only.
Compute the features from the measured tactile, before any tactile augmentation: scaling the tactile but not the
force would itself show up as residual.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs
import torch
from torch import nn
import torch.nn.functional as F

RAW = Path(__file__).resolve().parents[1] / 'dataset/raw_data/sock_regrasping_dataset_v4'
TAXEL_CHANNELS = 90
BASELINE_FRAMES = 5     # start of an episode: grippers open, no contact (same as tactile_augment.py)
SIDES = {  # tactile slice, gripper-width index, force indices (7 arm joints + first finger joint) in the 216-d state
    'left': dict(tactile=slice(126, 216), width=7, force=tuple(range(18, 26))),
    'right': dict(tactile=slice(36, 126), width=16, force=tuple(range(27, 35))),
}


@dataclass
class ResidualTactileConfig:
    subtract: bool = True
    codes: int = 0
    feature_dim: int = 8
    force_steps: int = 20       # 2 s at 10 Hz
    window: int = 10            # 1 s of residual
    contact_scale: float = 100.  # counts; contact = asinh(counts / scale), so that light contacts are not ignored
    diagonal_sigma: bool = True
    hidden: int = 64
    folds: int = 4
    direct: bool = False

    @property
    def output_dim(self):
        return TAXEL_CHANNELS if self.direct else self.feature_dim


def history(x, steps):
    """(T, C) -> (T, steps, C), oldest first; the first frame is repeated before the start."""
    index = torch.arange(len(x), device=x.device)[:, None] - torch.arange(steps - 1, -1, -1, device=x.device)
    return x[index.clamp(min=0)]


def gaussian_nll(mu, log_var, target):
    """Mean over channels, i.e. the Gaussian likelihood also when one sigma is shared by all channels."""
    return (log_var + (target - mu) ** 2 * torch.exp(-log_var)).mean()


class ForcePredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gru = nn.GRU(len(SIDES['left']['force']), config.hidden, batch_first=True)
        self.body = nn.Sequential(nn.Dropout(.2), nn.Linear(config.hidden, 128), nn.ReLU(), nn.Dropout(.2))
        self.mu = nn.Linear(128, TAXEL_CHANNELS)
        self.log_var = nn.Linear(128, TAXEL_CHANNELS if config.diagonal_sigma else 1)

    def forward(self, force):
        x = self.body(self.gru(force)[0][:, -1])
        return self.mu(x), self.log_var(x).clamp(-7, 7).expand(-1, TAXEL_CHANNELS)


class VectorQuantizer(nn.Module):
    """Cosine nearest code with a straight-through gradient; codes follow an EMA, unused codes restart on a sample."""
    def __init__(self, codes, dim, decay=.98):
        super().__init__()
        self.decay = decay
        self.register_buffer('codebook', F.normalize(torch.randn(codes, dim), dim=1))
        self.register_buffer('usage', torch.full((codes,), 1 / codes))      # EMA share of the samples

    def forward(self, h):
        index = (h @ self.codebook.T).argmax(1)
        q = self.codebook[index]
        if self.training:
            self._update(h.detach(), index)
        return h + (q - h).detach(), index, ((h - q.detach()) ** 2).sum(1).mean()

    @torch.no_grad()
    def _update(self, h, index):
        one_hot = F.one_hot(index, len(self.codebook)).to(h.dtype)
        count = one_hot.sum(0)
        self.usage.mul_(self.decay).add_((1 - self.decay) * count / len(h))
        used = count > 0
        mean = F.normalize((one_hot.T @ h)[used], dim=1)
        self.codebook[used] = F.normalize(self.decay * self.codebook[used] + (1 - self.decay) * mean, dim=1)
        dead = self.usage < .01 / len(self.codebook)
        if dead.any():
            self.codebook[dead] = h[torch.randint(len(h), (int(dead.sum()),), device=h.device)]
            self.usage[dead] = 1 / len(self.codebook)


class EventEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.feature_dim
        self.conv = nn.Sequential(nn.Conv1d(TAXEL_CHANNELS, 64, 1), nn.GELU(), nn.Conv1d(64, 64, 3, padding=1), nn.GELU())
        self.head = nn.Linear(128, dim)
        self.vq = VectorQuantizer(config.codes, dim) if config.codes else None
        self.film = nn.Linear(dim, 2 * TAXEL_CHANNELS)
        self.decoder = nn.Sequential(nn.Linear(TAXEL_CHANNELS, 128), nn.GELU(), nn.Linear(128, TAXEL_CHANNELS))

    def forward(self, residual):
        """(B, window, 90) -> h (B, dim), code index or None, commitment loss."""
        x = self.conv(residual.transpose(1, 2))
        h = F.normalize(self.head(torch.cat([x.mean(2), x.amax(2)], 1)), dim=1)
        return self.vq(h) if self.vq is not None else (h, None, h.new_zeros(()))

    def reconstruct(self, h, mu):
        gain, shift = self.film(h).chunk(2, dim=1)
        x = (1 + gain) * mu + shift
        return x + self.decoder(x)


class SideEncoder(nn.Module):
    """Predictors of the cross-fit folds + event encoder + scaling of one gripper."""
    def __init__(self, side, config):
        super().__init__()
        self.side, self.config = side, config
        self.predictors = nn.ModuleList(ForcePredictor(config) for _ in range(config.folds if config.subtract else 0))
        self.event = None if config.direct else EventEncoder(config)
        self.register_buffer('force_mean', torch.zeros(len(SIDES[side]['force'])))
        self.register_buffer('force_std', torch.ones(len(SIDES[side]['force'])))
        self.register_buffer('contact_std', torch.ones(()))

    def contact(self, states, baseline=None):
        """(T, 216) -> (T, 90) compressed contact. Subtract before float32: contact is small against a ~34000 baseline."""
        x = states[:, SIDES[self.side]['tactile']].double()
        baseline = x[:BASELINE_FRAMES].mean(0) if baseline is None else baseline.double()
        return torch.asinh((x - baseline) / self.config.contact_scale).float() / self.contact_std

    def force(self, states):
        return (states[:, list(SIDES[self.side]['force'])].float() - self.force_mean) / self.force_std

    def predict(self, force_history, fold=None):
        """Mean over the folds, or only predictor `fold` (the one that did not see this training episode)."""
        if not self.config.subtract:
            zero = force_history.new_zeros(len(force_history), TAXEL_CHANNELS)
            return zero, zero
        nets = self.predictors if fold is None else [self.predictors[fold]]
        out = [net(force_history) for net in nets]
        return torch.stack([m for m, _ in out]).mean(0), torch.stack([v for _, v in out]).mean(0)

    def forward(self, states, fold=None, baseline=None):
        """One episode (T, 216) from its first frame -> dict of per-frame h (T, dim), code, mu, log_var, contact, residual."""
        contact = self.contact(states, baseline)
        mu, log_var = self.predict(history(self.force(states), self.config.force_steps), fold)
        residual = contact - mu
        if self.event is None:
            return dict(h=residual, code=None, mu=mu, log_var=log_var, contact=contact, residual=residual)
        h, code, _ = self.event(history(residual, self.config.window))
        return dict(h=h, code=code, mu=mu, log_var=log_var, contact=contact, residual=residual)


def save_side(path, model, **info):
    torch.save(dict(side=model.side, config=asdict(model.config), state=model.state_dict(), info=info), path)


def load_side(path, device='cpu'):
    """Frozen encoder of one gripper and the info saved with it (training episodes -> fold, metrics)."""
    data = torch.load(path, map_location=device, weights_only=True)
    model = SideEncoder(data['side'], ResidualTactileConfig(**data['config']))
    model.load_state_dict(data['state'])
    return model.to(device).eval().requires_grad_(False), data['info']


def causal_savgol(x, length):
    """Endpoint estimate from the last `length` frames, as StateFilter in rt_control_ACT_xela.py; the first frames repeat x[0]."""
    padded = np.concatenate([np.repeat(x[:1], length - 1, 0), x])
    windows = np.lib.stride_tricks.sliding_window_view(padded, length, axis=0)
    return windows @ savgol_coeffs(length, 2, pos=length - 1, use='dot')


def load_demos(dataset_dir, split, limit=None):
    """[(split/episode, states (T, 216))] of a v4 split, smoothed with past frames only. The prepared dataset gives the
    episodes and intervals; its own smoothing also uses later frames, which the robot does not have."""
    episodes, dataset_dir = [], Path(dataset_dir)
    prepared = np.load(dataset_dir / split / 'robot_states.npy', mmap_mode='r')
    for i, row in enumerate(pd.read_csv(dataset_dir / split / 'episodes.csv').head(limit or 10 ** 9).itertuples()):
        session = RAW / split / row.episode
        angles = pd.read_csv(session / 'angle.csv', header=None).to_numpy(float)
        torque = pd.read_csv(session / 'external_torque.csv', header=None).to_numpy(float)
        touch = pd.read_csv(session / 'tactile.csv')
        touch = touch[[c for c in touch if c.startswith(('can0_s1_', 'can1_s1_')) and not c.endswith('_time')]].to_numpy(float)
        if angles.shape != torque.shape or angles.shape[1] != 18 or touch.shape != (len(angles), 180):
            raise ValueError(f'{session}: unexpected shapes {angles.shape} {torque.shape} {touch.shape}')
        states = np.concatenate([angles, causal_savgol(torque, 30), causal_savgol(touch, 15)], 1)[row.start:row.end]
        if not np.allclose(states[:, :18], prepared[i, :len(states), :18]):
            raise ValueError(f'{session}: joint angles differ from {dataset_dir / split} episode {i}')
        episodes.append((f'{split}/{row.episode}', states))
    return episodes


class ResidualTactileFeatures:
    """Frozen encoders of both grippers -> the (T, 2 * feature_dim) vector (left, right) that ACT gets after its state."""
    def __init__(self, folder, device='cpu'):
        self.folder, self.device = Path(folder), device
        loaded = {side: load_side(self.folder / f'{side}.pt', device) for side in SIDES}
        self.models = {side: model for side, (model, _) in loaded.items()}
        self.folds = {side: info['folds'] for side, (_, info) in loaded.items()}
        dims = {model.config.output_dim for model in self.models.values()}
        if len(dims) != 1 or any(model.side != side for side, model in self.models.items()):
            raise ValueError(f'{folder}: left.pt and right.pt do not belong together')
        self.feature_dim = dims.pop()

    @torch.inference_mode()
    def episode(self, states, name=None):
        """states (T, 216) from the first frame, smoothed with past frames only. An episode the predictor was trained on
        (`name` in its folds) uses the fold that did not see it."""
        x = torch.as_tensor(np.asarray(states, dtype=np.float64), device=self.device)
        out = []
        for side, model in self.models.items():
            fold = self.folds[side].get(name) if model.config.subtract else None
            h = model(x, fold=fold)['h']
            # Unit vectors -> about unit variance per channel, like the normalized state. The residual is already scaled.
            out.append(h if model.config.direct else h * self.feature_dim ** .5)
        return torch.cat(out, 1).cpu().numpy()

    def split(self, dataset_dir, split):
        """Episode name -> features of every demo of a split."""
        return {name.split('/', 1)[1]: self.episode(states, name) for name, states in load_demos(dataset_dir, split)}


def checkpoint_features(ckpt, config, device='cpu'):
    """Encoders saved next to an ACT checkpoint, or None for a policy without residual tokens."""
    return ResidualTactileFeatures(Path(ckpt).with_name('residual_tactile'), device) if config.get('residual_tactile_dim') else None
