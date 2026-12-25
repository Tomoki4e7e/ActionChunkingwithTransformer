"""Model ⑫b (analysis/modality_gate/README.md): ACT whose ARM outputs are a learned, per-sample weighting of five per-modality
predictions (image, joints, torque, left touch, right touch), while the gripper and every other output stay on ④'s joint path.
Same arguments as imitate_episodes.py (④'s token layout: --separate_tactile_token, state 216). Nothing in the existing model or
training code is edited: this file installs new modules and a new forward on the DETRVAE instance and patches make_policy.

Arm path: tokens [latent, joints, torque, left touch, right touch] + the image tokens of ④'s backbone / input_proj. The shared
transformer encoder runs a second time with a block mask (each modality reads only itself and the latent; the latent reads only
itself); the shared decoder runs once per modality with the cross-attention limited to the latent + that modality, a learned branch
embedding added to the queries. arm_head gives mean and log variance of the 14 arm channels per chunk step.
Weights per sample and arm: w_m = softmax_m(-mean log variance over the arm's channels and the chunk), gradient stopped.
Loss: ④'s (L1 over the whole output, fused arm channels included, + KL) + NLL_WEIGHT x mean Gaussian NLL of every branch.
Checkpoints: only epoch 16000, last and best. modality_weight.json beside them marks the model for analysis/modality_gate/eval_act.py."""
import json, os, sys, types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ARM = [*range(7), *range(9, 16)]
BRANCHES = ['image', 'joints', 'torque', 'ltouch', 'rtouch']
NLL_WEIGHT = float(os.environ.get('MW_NLL_WEIGHT', 0.1))


def install(net):
    """net: DETRVAE of a camera ACT with ④'s layout. Adds the arm-branch modules (created with a forked RNG, so ④'s own weights
    start exactly as in ④) and replaces forward."""
    if not net.separate_tactile_token or net.residual_tactile_dim or net.plan_prefix_len or net.proprio_dim != 36:
        raise ValueError('⑫b needs ④\'s layout: state 216, separate tactile token, no residual / plan tokens')
    d = net.transformer.d_model
    with torch.random.fork_rng(devices=[]):
        net.mw_proj = nn.ModuleDict({'joints': nn.Linear(18, d), 'torque': nn.Linear(18, d), 'ltouch': nn.Linear(90, d), 'rtouch': nn.Linear(90, d)})
        net.mw_prefix_pos = nn.Embedding(5, d)                       # latent, joints, torque, ltouch, rtouch
        net.mw_branch = nn.Embedding(len(BRANCHES), d)
        net.mw_arm_head = nn.Linear(d, 2 * len(ARM))
        nn.init.zeros_(net.mw_arm_head.weight); nn.init.zeros_(net.mw_arm_head.bias)
    net.forward = types.MethodType(forward, net)
    net._mw = {}
    return net


def cvae(self, proprio, tactile, actions, is_pad, latent_sample, bs):
    """④'s CVAE encoder (copied from DETRVAE.forward) -> latent_input, mu, logvar."""
    from detr.models.detr_vae import reparametrize
    if actions is not None:
        action_embed = self.encoder_action_proj(actions.float())
        prefix = [self.cls_embed.weight.expand(bs, -1), self.encoder_joint_proj(proprio), self.encoder_tactile_proj(tactile)]
        encoder_input = torch.cat([torch.stack(prefix, dim=1), action_embed], dim=1).transpose(0, 1)
        is_pad = torch.cat([is_pad.new_zeros((bs, len(prefix))), is_pad], dim=1)
        pos_embed = self.pos_table.clone().detach().permute(1, 0, 2)
        out = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)[0]
        info = self.latent_proj(out); mu, logvar = info[:, :self.latent_dim], info[:, self.latent_dim:]
        return self.latent_out_proj(reparametrize(mu, logvar)), mu, logvar
    if latent_sample is None:
        latent_sample = self.latent_out_proj.weight.new_zeros(bs, self.latent_dim)
    return self.latent_out_proj(latent_sample), None, None


def forward(self, qpos, image, env_state, actions=None, is_pad=None, *, latent_sample=None, plan=None, plan_valid=None):
    from detr.models.detr_vae import drop_token
    if plan is not None:
        raise ValueError('⑫b has no plan prefix')
    bs = qpos.shape[0]
    proprio, tactile = qpos.float().split([36, 180], dim=-1)
    latent_input, mu, logvar = cvae(self, proprio, tactile, actions, is_pad, latent_sample, bs)
    feats, poss = [], []
    for cam_id, _ in enumerate(self.camera_names):
        f, p = self.backbones[0](image[:, cam_id]); feats.append(self.input_proj(f[0])); poss.append(p[0])
    src, pos = torch.cat(feats, axis=3), torch.cat(poss, axis=3)
    # ---- ④'s path (gripper and every other output)
    proprio_input, tactile_input = self.input_proj_robot_state(proprio), self.input_proj_tactile(tactile)
    if self.training:
        proprio_input = drop_token(proprio_input, self.proprio_dropout); tactile_input = drop_token(tactile_input, self.tactile_dropout)
    hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight,
                          tactile_input=tactile_input)[0]
    a_hat, is_pad_hat = self.action_head(hs), self.is_pad_head(hs)
    # ---- arm path
    T = self.transformer
    img = src.flatten(2).permute(2, 0, 1)                                                     # (HW, B, D)
    img_pos = pos.flatten(2).permute(2, 0, 1).repeat(1, bs, 1)
    tok = [latent_input, self.mw_proj['joints'](proprio[:, :18]), self.mw_proj['torque'](proprio[:, 18:36]),
           self.mw_proj['ltouch'](tactile[:, 90:]), self.mw_proj['rtouch'](tactile[:, :90])]         # state 126-215 left, 36-125 right
    memory_in = torch.cat([torch.stack(tok), img])
    mpos = torch.cat([self.mw_prefix_pos.weight[:, None].repeat(1, bs, 1), img_pos])
    group = torch.tensor([0, 2, 3, 4, 5] + [1] * img.shape[0], device=src.device)           # 0 latent, 1 image, 2 joints, 3 torque, 4 / 5 touch
    S = len(group)
    enc_mask = ~((group[:, None] == group[None, :]) | ((group[None, :] == 0) & (group[:, None] != 0)))
    memory = T.encoder(memory_in, mask=enc_mask, pos=mpos)
    mus, lvs = [], []
    for b, g in enumerate([1, 2, 3, 4, 5]):
        mem_mask = ~((group == g) | (group == 0))[None].expand(self.num_queries, S)
        qpos_b = (self.query_embed.weight + self.mw_branch.weight[b])[:, None].repeat(1, bs, 1)
        h = T.decoder(torch.zeros_like(qpos_b), memory, memory_mask=mem_mask, pos=mpos, query_pos=qpos_b)[0].transpose(0, 1)   # (B, Q, D), layer 1 as ④
        o = self.mw_arm_head(h); mus.append(o[..., :len(ARM)]); lvs.append(o[..., len(ARM):].clamp(-8, 6))
    mu_b, lv_b = torch.stack(mus, 1), torch.stack(lvs, 1)                                     # (B, 5, Q, 14)
    score = torch.stack([-lv_b[..., :7].mean((2, 3)), -lv_b[..., 7:].mean((2, 3))], -1).detach()   # (B, 5, 2)
    w = torch.softmax(score, 1)
    wq = torch.cat([w[:, :, None, :1].expand(-1, -1, 1, 7), w[:, :, None, 1:].expand(-1, -1, 1, 7)], -1)   # (B, 5, 1, 14)
    fused = (wq * mu_b).sum(1)
    sel = torch.zeros(a_hat.shape[-1], dtype=torch.bool, device=a_hat.device); sel[ARM] = True
    a_out = a_hat.clone(); a_out[..., ARM] = fused
    self._mw = dict(mu=mu_b, lv=lv_b, w=w, full=a_hat)
    return a_out, is_pad_hat, [mu, logvar]


def make_weight_policy(config):
    from policy import ACTPolicy

    class WeightACTPolicy(ACTPolicy):
        def __call__(self, qpos, image, actions=None, is_pad=None, **kw):
            out = super().__call__(qpos, image, actions, is_pad, **kw)
            if actions is not None:
                m = self.model._mw; a = actions[:, :self.model.num_queries, ARM][:, None]
                valid = (~is_pad[:, :self.model.num_queries])[:, None, :, None].float()
                nll = (.5 * (m['lv'] + (m['mu'] - a) ** 2 / m['lv'].exp()) * valid).sum() / (valid.sum() * len(ARM) * len(BRANCHES))
                out['mw_nll'] = nll
                for i, b in enumerate(BRANCHES): out[f'mw_w_{b}'] = m['w'][:, i].mean().detach()
                out['loss'] = out['loss'] + NLL_WEIGHT * nll
            return out

    policy = WeightACTPolicy(config, model_argv=[])
    install(policy.model)
    new = [p for n, p in policy.model.named_parameters() if n.startswith('mw_')]
    policy.optimizer.add_param_group({'params': new, 'lr': config['lr']})
    if config.get('ckpt_dir'):
        Path(config['ckpt_dir'], 'modality_weight.json').write_text(json.dumps(dict(branches=BRANCHES, arm=ARM, nll_weight=NLL_WEIGHT)))
    print(f'⑫b arm modality weighting: branches {BRANCHES}, NLL weight {NLL_WEIGHT}')
    return policy


if __name__ == '__main__':
    sys.path[:0] = [str(ROOT / 'src')]
    import imitate_episodes
    from goal_act import keep_few_checkpoints
    plain_make = imitate_episodes.make_policy
    imitate_episodes.make_policy = lambda cls, config: make_weight_policy(config) if cls == 'ACT' else plain_make(cls, config)
    torch.save = keep_few_checkpoints()
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
