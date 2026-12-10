"""Inference-only horizon selection in normalized Torobo joint coordinates."""
from dataclasses import dataclass
import math
import warnings

import torch


@dataclass(frozen=True)
class JointGroup:
    name: str
    indices: tuple
    weight: float = 1.


# Ordered exactly as Observations.robot / ToroboCommands in rt_control_ACT_xela.
XELA_GROUPS = (JointGroup('left_arm', tuple(range(7))), JointGroup('left_finger', (7,)),
               JointGroup('right_arm', tuple(range(9, 16))), JointGroup('right_finger', (16,)))
COMMAND_INDICES = tuple(i for g in XELA_GROUPS for i in g.indices)


def parse_groups(spec):
    if spec is None:
        return XELA_GROUPS
    groups = tuple(JointGroup(g['name'], tuple(g['indices']), g.get('weight', 1.)) for g in spec)
    indices = [i for g in groups for i in g.indices]
    if (not groups or any(not g.indices or not math.isfinite(g.weight) or g.weight <= 0 for g in groups)
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or i not in COMMAND_INDICES for i in indices)):
        raise ValueError('Expected disjoint groups of independent XELA command joints with positive weights')
    return groups


@dataclass(frozen=True)
class AACConfig:
    horizon: int
    min_chunk_size: int
    max_chunk_size: int
    fallback_h: int
    num_samples: int = 20
    candidate_batch_size: int = 5
    covariance_eps: float = 1e-6
    use_motion_constraint: bool = True
    motion_alpha: float = None
    entropy_groups: tuple = XELA_GROUPS
    motion_groups: tuple = XELA_GROUPS
    collapse_threshold: float = 1e-5
    log_diagnostics: bool = True

    @classmethod
    def from_settings(cls, horizon, settings):
        options = dict(settings)
        for key in ('enabled', 'shadow'):
            options.pop(key, None)
        for key in ('entropy_groups', 'motion_groups'):
            options[key] = parse_groups(options.get(key))
        if options.get('max_chunk_size') is None:
            options['max_chunk_size'] = horizon
        options.setdefault('min_chunk_size', min(2, horizon))
        options.setdefault('fallback_h', options['min_chunk_size'])
        return cls(horizon=horizon, **options)

    def __post_init__(self):
        if type(self.use_motion_constraint) is not bool or type(self.log_diagnostics) is not bool:
            raise ValueError('use_motion_constraint and log_diagnostics must be booleans')
        sizes = (self.min_chunk_size, self.max_chunk_size, self.horizon, self.num_samples,
                 self.candidate_batch_size, self.fallback_h)
        if any(type(size) is not int for size in sizes):
            raise ValueError('AAC horizons and sample counts must be integers')
        if not 1 <= self.min_chunk_size <= self.fallback_h <= self.max_chunk_size <= self.horizon:
            raise ValueError('Expected 1 <= min_chunk_size <= fallback_h <= max_chunk_size <= horizon')
        if self.num_samples < 2 or self.candidate_batch_size < 1:
            raise ValueError('Expected num_samples >= 2 and candidate_batch_size >= 1')
        if not math.isfinite(self.covariance_eps) or self.covariance_eps <= 0:
            raise ValueError('covariance_eps must be positive and finite')
        if not math.isfinite(self.collapse_threshold) or self.collapse_threshold < 0:
            raise ValueError('collapse_threshold must be nonnegative and finite')
        if self.use_motion_constraint and (self.motion_alpha is None or not math.isfinite(self.motion_alpha)
                                           or self.motion_alpha < 0):
            raise ValueError('Set a calibrated nonnegative motion_alpha or disable the motion constraint')
        if self.num_samples <= max(len(g.indices) for g in self.entropy_groups):
            warnings.warn('Sample covariance is rank deficient: increase num_samples or check covariance_eps')


def compute_joint_action_entropy(candidates, groups, eps):
    # Batch covariance over H. Double precision keeps eps effective on singular samples.
    step_entropy = candidates.new_zeros(candidates.shape[1], dtype=torch.float64)
    for group in groups:
        x = candidates[:, :, group.indices].transpose(0, 1).double()
        centered = x - x.mean(dim=1, keepdim=True)
        cov = centered.transpose(1, 2) @ centered / (len(candidates) - 1)
        cov.diagonal(dim1=-2, dim2=-1).add_(eps)
        sign, logdet = torch.linalg.slogdet(cov)
        entropy = .5 * (len(group.indices) * math.log(2 * math.pi * math.e) + logdet)
        step_entropy += group.weight * entropy.masked_fill(sign != 1, float('nan'))
    return step_entropy


def select_entropy_horizon(mean_entropy, minimum, maximum):
    h = 1 if len(mean_entropy) == 1 else 1 + mean_entropy.diff().argmax().item()
    return max(minimum, min(maximum, h))


def joint_motion_magnitude(chunk, reference, groups):
    """Chunk and current state share action normalization and channel ordering."""
    return sum(g.weight * torch.linalg.vector_norm(chunk[..., g.indices] - reference[..., g.indices], dim=-1)
               for g in groups)


def select_motion_horizon(magnitude, alpha):
    crossings = torch.nonzero(magnitude > alpha)
    return 1 + crossings[0].item() if len(crossings) else len(magnitude)


def select_adaptive_horizon(candidates, nominal, reference, config):
    """All three tensors are action-normalized. A bad nominal must never be executed."""
    if nominal.ndim != 2 or nominal.shape[0] != config.horizon or nominal.shape[1:] != reference.shape:
        raise ValueError('Unexpected nominal chunk or current action reference shape')
    if candidates.shape != (config.num_samples, *nominal.shape):
        raise ValueError('Unexpected candidate chunk shape')
    if not nominal.isfinite().all():
        raise ValueError('Nonfinite nominal ACT prediction')
    if not candidates.isfinite().all() or not reference.isfinite().all():
        raise FloatingPointError('Nonfinite candidates or action reference')
    entropy = compute_joint_action_entropy(candidates, config.entropy_groups, config.covariance_eps)
    mean = entropy.cumsum(0) / torch.arange(1, len(entropy) + 1, device=entropy.device)
    magnitude = joint_motion_magnitude(nominal, reference, config.motion_groups)
    if not (mean.isfinite().all() and entropy.isfinite().all() and magnitude.isfinite().all()):
        raise FloatingPointError('Nonfinite covariance, entropy or displacement')
    he = select_entropy_horizon(mean, config.min_chunk_size, config.max_chunk_size)
    hm = select_motion_horizon(magnitude, config.motion_alpha) if config.use_motion_constraint else None
    h = min(config.max_chunk_size, max(he, hm or 1))
    indices = [i for group in config.entropy_groups for i in group.indices]
    std = candidates[:, :, indices].double().std(dim=0)
    return dict(h_star=h, h_entropy=he, h_motion=hm, step_entropy=entropy, mean_entropy=mean,
                entropy_diff=mean.diff(), motion_magnitude=magnitude, joint_indices=indices,
                candidate_std_mean=std.mean().item(), candidate_std_per_joint=std.mean(0),
                candidate_std_per_timestep=std.mean(1))
