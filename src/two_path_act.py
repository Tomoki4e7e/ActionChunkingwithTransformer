"""ACT with separate encoder passes for the grippers and the arms, and torque hiding on the arm pass (model ③', 'two_path').
Criteria and results: analysis/two_path_arm_touch/README.md; why: analysis/why_touch_unused/README.md. Run-time patches only; the other
models and training scripts are unchanged and nothing here is active unless this file is run or loads a checkpoint with MARKER.

Tokens: [latent, proprio (angles + torque), tactile (180), strength left, strength right] + image; the same weights in both passes.
  * gripper pass: exactly the computation of ④ (the strength tokens are masked everywhere). Gives every output except the arms.
    It is trained with ④'s full loss: its arm predictions are compared with the teacher too, but never used at inference.
  * arm pass: the tactile token is masked everywhere (encoder and decoder), the strength tokens are visible. Gives the arm outputs.
    Training only: per sample and per hand the 9 external torques of the proprio token are set to 0 after normalisation (= the train
    mean) with probability TORQUE_HIDE. Not in validation, evaluation or on the robot. The gripper pass always sees the torque.
Strength: arm_touch_act.ArmTouchFeatures with k = 0 (log/arm_touch_features/s1).

  python src/two_path_act.py <imitate_episodes arguments> --residual_tactile log/arm_touch_features/s1"""
import json, os, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
import arm_touch_act as AF  # noqa: E402
from policy import ACTPolicy  # noqa: E402

MARKER = 'two_path.json'
ARM = [*range(7), *range(9, 16)]
TORQUE = {'left': slice(18, 27), 'right': slice(27, 36)}
TACTILE, STRENGTH = [2], [3, 4]
TORQUE_HIDE = 0.5


def install(net, torque_hide=TORQUE_HIDE):
    if not net.separate_tactile_token or net.residual_tactile_dim != 1 or net.plan_prefix_len:
        raise ValueError('two_path needs the tokens [latent, proprio, tactile, strength, strength] + image')
    enc, dec = net.transformer.encoder, net.transformer.decoder
    enc_plain, dec_plain = enc.forward, dec.forward
    state = {}

    def keep_input(module, inputs):
        state['proprio'] = inputs[0][:, :net.proprio_dim].float()

    def hidden_torque(token):
        """Change of the proprio token (batch, dim) when the torques of the drawn hands are 0."""
        x = state['proprio']
        if 'rng' not in state:      # own generator: the random numbers of the rest of the training stay those of ④
            state['rng'] = torch.Generator(x.device); state['rng'].manual_seed(7)
        hide = torch.rand(len(x), 2, device=x.device, generator=state['rng']) < torque_hide
        part = torch.zeros_like(x)
        for i, channels in enumerate(TORQUE.values()):
            part[:, channels] = x[:, channels] * hide[:, i:i + 1]
        kept = (token != 0).any(1, keepdim=True)        # --proprio_dropout may have dropped the whole token
        state['hide'] = hide
        return -(part @ net.input_proj_robot_state.weight.T) * kept

    def enc_forward(src, mask=None, src_key_padding_mask=None, pos=None):
        if mask is not None:
            raise ValueError('unexpected encoder mask')
        out = []
        for blocked in (STRENGTH, TACTILE):             # gripper pass, arm pass
            m = torch.zeros(len(src), len(src), dtype=torch.bool, device=src.device)
            m[:, blocked] = True
            m[blocked, blocked] = False
            x = src
            if blocked is TACTILE and net.training and torque_hide > 0:
                x = torch.cat([src[:1], (src[1] + hidden_torque(src[1]))[None], src[2:]])
            out.append(enc_plain(x, mask=m, src_key_padding_mask=src_key_padding_mask, pos=pos))
        return torch.cat(out, 1)                        # (tokens, 2 batch, dim)

    def dec_forward(tgt, memory, **kw):
        if kw.get('memory_mask') is not None:
            raise ValueError('unexpected memory mask')
        out = []
        for part, blocked in zip(memory.chunk(2, 1), (STRENGTH, TACTILE)):
            m = torch.zeros(len(tgt), len(memory), dtype=torch.bool, device=tgt.device)
            m[:, blocked] = True
            out.append(dec_plain(tgt, part, **dict(kw, memory_mask=m)))
        return torch.cat(out, 2)                        # (layers, queries, 2 batch, dim)

    def combine(module, inputs, out):
        a_hat, is_pad_hat, latent = out
        grip, arm = a_hat.chunk(2)
        net._grip_pass_arm = grip[..., ARM]
        sel = torch.zeros(a_hat.shape[-1], dtype=torch.bool, device=a_hat.device)
        sel[ARM] = True
        return torch.where(sel, arm, grip), is_pad_hat.chunk(2)[0], latent

    net.register_forward_pre_hook(keep_input)
    enc.forward, dec.forward = enc_forward, dec_forward
    net.register_forward_hook(combine)
    net._two_path = state
    return net


class TwoPathPolicy(ACTPolicy):
    def __init__(self, config, torque_hide=TORQUE_HIDE):
        super().__init__(config, model_argv=[])
        install(self.model, torque_hide)

    def __call__(self, qpos, image, actions=None, is_pad=None, **kw):
        out = super().__call__(qpos, image, actions, is_pad, **kw)
        if actions is not None:         # the arm part of ④'s loss on the gripper pass, in the same units as l1
            n = self.model.num_queries
            valid = ~is_pad[:, :n].unsqueeze(-1)
            error = (actions[:, :n][..., ARM] - self.model._grip_pass_arm).abs()
            out['l1_grip_pass_arm'] = (error * valid).sum() / (valid.sum().clamp_min(1) * actions.shape[-1])
            out['loss'] = out['loss'] + out['l1_grip_pass_arm']
        return out


def make_two_path_policy(config):
    policy = TwoPathPolicy(config)
    if config.get('ckpt_dir'):
        Path(config['ckpt_dir'], MARKER).write_text(json.dumps(dict(torque_hide=TORQUE_HIDE)))
    print(f'two encoder passes; torque of a hand hidden from the arm pass with p={TORQUE_HIDE} in training')
    return policy


def load_two_path_policy(ckpt, device):
    """-> model, config, features. Strict load."""
    import yaml
    ckpt = Path(ckpt)
    if not ckpt.with_name(MARKER).is_file():
        raise ValueError(f'{ckpt}: not a two_path model')
    config = yaml.safe_load(ckpt.with_name('config.yaml').read_text())
    model = make_two_path_policy(dict(config, device=device, pretrained_backbone=False, ckpt_dir=None))
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    return model.to(device).eval(), config, AF.ArmTouchFeatures(ckpt.with_name('residual_tactile'))


def keep_rolling(save, holder):
    """torch.save that also keeps weights + optimizer of the newest 1000-epoch mark (policy_rolling.pt), so a stopped run is not lost."""
    import re

    def rolling(obj, path, *a, **k):
        mark = re.search(r'policy_epoch_(\d+)_seed', str(path))
        if mark and int(mark.group(1)) % 1000 == 0 and holder.get('policy') is not None:
            target = Path(path).with_name('policy_rolling.pt')
            save(dict(epoch=int(mark.group(1)), model=obj, optimizer=holder['policy'].optimizer.state_dict()), target.with_suffix('.tmp'))
            os.replace(target.with_suffix('.tmp'), target)
        return save(obj, path, *a, **k)
    return rolling


if __name__ == '__main__':
    holder = {}

    def make(config):
        holder['policy'] = make_two_path_policy(config)
        return holder['policy']
    AF.make_arm_touch_policy = make
    module = AF.patch_training()
    torch.save = keep_rolling(torch.save, holder)
    if '--wandb' in sys.argv:
        import wandb
        inner = wandb.init

        def init(config=None, **kw):
            run = inner(config=config, **kw)
            run.config.update(dict(two_path=True, torque_hide_p=TORQUE_HIDE, torque_hide_unit='per sample and hand, arm pass, training only',
                                   difference_to_base='separate encoder passes: gripper pass = ④, arm pass sees strength instead of the tactile token; torque hiding'),
                              allow_val_change=True)
            return run
        wandb.init = init
    module.main(vars(module.training_parser().parse_args()))
