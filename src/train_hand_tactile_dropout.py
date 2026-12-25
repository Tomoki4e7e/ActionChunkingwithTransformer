"""imitate_episodes.py with per-hand tactile dropout instead of (or besides) the whole-token --tactile_dropout. Same arguments.
  * training only, decoder side only (the CVAE encoder keeps the full touch, inference never drops):
    per sample and per hand, with HAND_TACTILE_DROP [0.3], that hand's tactile values are hidden before the tactile token is made.
    'Hidden' = the normalized values set to 0, so that hand adds nothing to the linear tactile projection; when both hands happen to
    be hidden the whole token is zeroed, exactly as --tactile_dropout does it.
  * nothing is added to the model: it is a forward pre-hook on input_proj_tactile, so the checkpoint is the plain ACT of imitate_episodes.py.
Recorded tactile order (state_dim 216): right hand 90 values, then left hand 90 values."""
import os

import torch

import imitate_episodes
from detr.models import detr_vae

DROP = float(os.environ.get('HAND_TACTILE_DROP', .3))
plain_init = detr_vae.DETRVAE.__init__


def hide_hands(module, args):
    tactile, = args
    if not module.training or DROP <= 0:
        return None
    if tactile.shape[-1] % 2:
        raise ValueError(f'Expected an even number of tactile values (two hands), got {tactile.shape[-1]}')
    hidden = torch.rand(*tactile.shape[:-1], 2, device=tactile.device) < DROP       # (batch, hand)
    module._both_hidden = hidden.all(-1)
    keep = (~hidden).to(tactile.dtype).repeat_interleave(tactile.shape[-1] // 2, dim=-1)
    return (tactile * keep,)


def zero_if_both(module, args, out):
    both = getattr(module, '_both_hidden', None)
    module._both_hidden = None
    if not module.training or both is None:
        return None
    return out * (~both).to(out.dtype).unsqueeze(-1)


def init(self, *args, **kwargs):
    plain_init(self, *args, **kwargs)
    if hasattr(self, 'input_proj_tactile'):
        self.input_proj_tactile.register_forward_pre_hook(hide_hands)
        self.input_proj_tactile.register_forward_hook(zero_if_both)
        print(f'per-hand tactile dropout {DROP}')


if __name__ == '__main__':
    detr_vae.DETRVAE.__init__ = init
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
