"""Model ⑬ (reference of the modality-weight study, analysis/modality_gate/README.md): ACT with a fixed hand split of the touch.
The arm outputs never see the touch; the gripper outputs (and every other output channel) see everything. ④'s network, tokens,
settings and seed; same parameters (the state dict loads into plain ACT and back). Same arguments as imitate_episodes.py.
Nothing in the existing model or training code is edited: this file patches make_policy at run time, like goal_act.py.

How the touch is kept from the arm outputs (prefix tokens of ④: [latent, proprio (angles + torque), tactile] + image tokens):
  * transformer encoder: no token except the tactile token itself may attend to the tactile token (attention mask), so no other
    memory token carries touch;
  * decoder: run twice on the same memory, once as usual and once with the tactile token masked out of the cross-attention;
    the arm channels (0-6 left, 9-15 right) come from the second pass, all other channels from the first.
At inference the CVAE latent is zero, so nothing of the touch reaches the arm outputs (checked in test_modality_split.py). In
training the latent comes from the CVAE encoder, which sees the touch and the teacher chunk, as in ④.
Checkpoints: only epoch 16000, last and best are written (goal_act.keep_few_checkpoints). The file modality_split.json beside the
checkpoints marks the model for the evaluation loader (analysis/modality_gate/eval_act.py)."""
import json, os, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {'hand': dict(blocked_tokens=[2], arm_channels=[*range(7), *range(9, 16)])}


def install(net, split='hand'):
    """net: DETRVAE of a camera ACT with separate_tactile_token and no residual / plan tokens."""
    spec = SPLITS[split]
    if not net.separate_tactile_token or net.residual_tactile_dim or net.plan_prefix_len:
        raise ValueError('the hand split needs ④\'s token layout: [latent, proprio, tactile] + image tokens')
    blocked, arm = spec['blocked_tokens'], torch.tensor(spec['arm_channels'])
    enc, dec = net.transformer.encoder, net.transformer.decoder
    enc_plain, dec_plain = enc.forward, dec.forward

    def enc_forward(src, mask=None, src_key_padding_mask=None, pos=None):
        if mask is not None:
            raise ValueError('unexpected encoder mask')
        S = src.shape[0]; m = torch.zeros(S, S, dtype=torch.bool, device=src.device)
        for b in blocked:
            m[:, b] = True; m[b, b] = False
        return enc_plain(src, mask=m, src_key_padding_mask=src_key_padding_mask, pos=pos)

    def dec_forward(tgt, memory, **kw):
        if kw.get('memory_mask') is not None:
            raise ValueError('unexpected memory mask')
        full = dec_plain(tgt, memory, **kw)
        m = torch.zeros(tgt.shape[0], memory.shape[0], dtype=torch.bool, device=tgt.device); m[:, blocked] = True
        kw = dict(kw, memory_mask=m)
        return torch.cat([full, dec_plain(tgt, memory, **kw)], 2)           # (layers, queries, 2 batch, dim)

    def combine(module, inputs, out):
        a_hat, is_pad_hat, latent = out; B = a_hat.shape[0] // 2
        full, no_touch = a_hat[:B], a_hat[B:]
        sel = torch.zeros(a_hat.shape[-1], dtype=torch.bool, device=a_hat.device); sel[arm.to(a_hat.device)] = True
        return torch.where(sel, no_touch, full), is_pad_hat[:B], latent

    enc.forward, dec.forward = enc_forward, dec_forward
    net.register_forward_hook(combine)
    net._modality_split = split
    return net


def make_split_policy(config, split):
    from policy import ACTPolicy
    policy = ACTPolicy(config, model_argv=[])
    install(policy.model, split)
    if config.get('ckpt_dir'):
        Path(config['ckpt_dir'], 'modality_split.json').write_text(json.dumps(dict(split=split, **SPLITS[split])))
    print(f'modality split "{split}": {SPLITS[split]}')
    return policy


if __name__ == '__main__':
    sys.path[:0] = [str(ROOT / 'src')]
    import imitate_episodes
    from goal_act import keep_few_checkpoints
    split = os.environ.get('MODALITY_SPLIT', 'hand')
    plain_make = imitate_episodes.make_policy
    imitate_episodes.make_policy = lambda cls, config: make_split_policy(config, split) if cls == 'ACT' else plain_make(cls, config)
    torch.save = keep_few_checkpoints()
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
