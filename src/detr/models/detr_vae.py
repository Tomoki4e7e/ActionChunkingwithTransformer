# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import torch
from torch import nn
from torch.autograd import Variable
from .backbone import build_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer

import numpy as np

import IPython
e = IPython.embed


def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class DETRVAE(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names,
                 separate_tactile_token=False, proprio_dropout=0.0, tactile_dropout=0.0,
                 residual_tactile_dim=0, plan_prefix_len=0, plan_prefix_dim=18):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        self.separate_tactile_token = separate_tactile_token
        self.proprio_dim = state_dim
        # State-input dropout (training only): per sample, the decoder-side state token is zeroed
        # (only its position embedding is left) so that the image has to carry the decision. The CVAE
        # encoder still sees the full state; inference never drops.
        for name, p in (('proprio_dropout', proprio_dropout), ('tactile_dropout', tactile_dropout)):
            if not 0 <= p < 1:
                raise ValueError(f'{name} must be in [0, 1), got {p}')
        if tactile_dropout > 0 and not separate_tactile_token:
            raise ValueError('tactile_dropout needs separate_tactile_token (the tactile values have no token of their own)')
        self.proprio_dropout = proprio_dropout
        self.tactile_dropout = tactile_dropout
        if separate_tactile_token:
            # Recorded channel order: joint angles, external torques, tactile values.
            if state_dim not in (36, 216) or backbones is None:
                raise ValueError('Separate tactile tokens require a camera ACT with state_dim 36 or 216')
            self.proprio_dim = {36: 28, 216: 36}[state_dim]
            tactile_dim = state_dim - self.proprio_dim
            self.input_proj_tactile = nn.Linear(tactile_dim, hidden_dim)
            self.encoder_tactile_proj = nn.Linear(tactile_dim, hidden_dim)
        prefix_len = 3 if separate_tactile_token else 2
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(self.proprio_dim, hidden_dim)
        else:
            # input_dim = state_dim + 7 # robot_state + env_state
            self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(self.proprio_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(prefix_len + num_queries, hidden_dim))

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        self.additional_pos_embed = nn.Embedding(prefix_len, hidden_dim)

        # Residual tactile tokens (residual_tactile.py), one per gripper: qpos carries 2 * residual_tactile_dim more
        # channels after state_dim. Decoder side only. The RNG is restored, so every other weight starts as without them.
        self.state_dim = state_dim
        self.residual_tactile_dim = residual_tactile_dim
        if residual_tactile_dim:
            if backbones is None:
                raise ValueError('residual_tactile_dim needs a camera ACT')
            with torch.random.fork_rng(devices=[]):
                self.input_proj_residual = nn.ModuleList(nn.Linear(residual_tactile_dim, hidden_dim) for _ in range(2))
                self.residual_pos_embed = nn.Embedding(2, hidden_dim)
        # Plan prefix tokens: the first steps of the plan the robot is already executing (the head of the previous
        # chunk's remainder, command channels only), one token per step. The new chunk continues it, so consecutive
        # chunks agree without temporal ensembling. A step without a plan takes a learned embedding. Decoder side only.
        self.plan_prefix_len = plan_prefix_len
        if plan_prefix_len:
            if backbones is None or not 0 < plan_prefix_len <= num_queries or not 0 < plan_prefix_dim <= state_dim:
                raise ValueError('plan_prefix_len needs a camera ACT, at most num_queries steps and plan_prefix_dim <= state_dim')
            with torch.random.fork_rng(devices=[]):
                self.input_proj_plan = nn.Linear(plan_prefix_dim, hidden_dim)
                self.plan_absent = nn.Parameter(torch.randn(hidden_dim) * 0.02)
                self.plan_pos_embed = nn.Embedding(plan_prefix_len, hidden_dim)

    def forward(self, qpos, image, env_state, actions=None, is_pad=None, *, latent_sample=None,
                plan=None, plan_valid=None):
        """
        qpos: batch, qpos_dim (+ 2 * residual_tactile_dim)
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        plan: batch, plan_prefix_len, plan_prefix_dim (normalized commands of the next steps); plan_valid: batch,
              plan_prefix_len bool, True where a plan is given. plan=None = no plan at any step.
        """
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        residual = None
        if self.residual_tactile_dim:
            if qpos.shape[1] != self.state_dim + 2 * self.residual_tactile_dim:
                raise ValueError(f'This policy has residual tactile tokens: expected {self.state_dim} state + '
                                 f'2 x {self.residual_tactile_dim} feature channels, got {qpos.shape[1]}')
            qpos, *residual = qpos.split([self.state_dim] + 2 * [self.residual_tactile_dim], dim=-1)
        proprio = qpos.float()
        tactile = None
        if self.separate_tactile_token:
            proprio, tactile = proprio.split([self.proprio_dim, self.input_proj_tactile.in_features], dim=-1)
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions.float()) # (bs, seq, hidden_dim)
            prefix = [self.cls_embed.weight.expand(bs, -1), self.encoder_joint_proj(proprio)]
            if tactile is not None:
                prefix.append(self.encoder_tactile_proj(tactile))
            encoder_input = torch.cat([torch.stack(prefix, dim=1), action_embed], dim=1).transpose(0, 1)
            is_pad = torch.cat([is_pad.new_zeros((bs, len(prefix))), is_pad], dim=1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = None
            if latent_sample is None:
                latent_sample = self.latent_out_proj.weight.new_zeros(bs, self.latent_dim)
            elif latent_sample.shape != (bs, self.latent_dim):
                raise ValueError(f'Expected latent_sample shaped {(bs, self.latent_dim)}, got {latent_sample.shape}')
            latent_input = self.latent_out_proj(latent_sample)

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # import ipdb;ipdb.set_trace()
            for cam_id, cam_name in enumerate(self.camera_names):
                features, pos = self.backbones[0](image[:, cam_id]) # HARDCODED
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
            # proprioception features
            proprio_input = self.input_proj_robot_state(proprio)
            tactile_input = self.input_proj_tactile(tactile) if tactile is not None else None
            if self.training:
                proprio_input = drop_token(proprio_input, self.proprio_dropout)
                if tactile_input is not None:
                    tactile_input = drop_token(tactile_input, self.tactile_dropout)
            prefix_pos, residual_input = self.additional_pos_embed.weight, None
            if residual is not None:
                residual_input = torch.stack([proj(h.float())
                                              for proj, h in zip(self.input_proj_residual, residual)])
                prefix_pos = torch.cat([prefix_pos, self.residual_pos_embed.weight])
            if self.plan_prefix_len:
                if plan is None:
                    plan_input = self.plan_absent.expand(bs, self.plan_prefix_len, -1)
                else:
                    if plan.shape != (bs, self.plan_prefix_len, self.input_proj_plan.in_features) or plan_valid.shape != plan.shape[:2]:
                        raise ValueError(f'Expected plan {(bs, self.plan_prefix_len, self.input_proj_plan.in_features)} '
                                         f'and plan_valid {(bs, self.plan_prefix_len)}, got {tuple(plan.shape)}, {tuple(plan_valid.shape)}')
                    plan_input = torch.where(plan_valid[..., None], self.input_proj_plan(plan.float()), self.plan_absent)
                plan_input = plan_input.transpose(0, 1)      # (steps, bs, dim), as the residual tokens
                residual_input = plan_input if residual_input is None else torch.cat([residual_input, plan_input])
                prefix_pos = torch.cat([prefix_pos, self.plan_pos_embed.weight])
            elif plan is not None:
                raise ValueError('This policy has no plan prefix tokens')
            # fold camera dimension into width dimension
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input,
                                  prefix_pos, tactile_input=tactile_input, residual_input=residual_input)[0]
        else:
            qpos = self.input_proj_robot_state(qpos.float())
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat, [mu, logvar]



class CNNMLP(nn.Module):
    def __init__(self, backbones, state_dim, camera_names):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.camera_names = camera_names
        self.action_head = nn.Linear(1000, state_dim) # TODO add more
        if backbones is not None:
            self.backbones = nn.ModuleList(backbones)
            backbone_down_projs = []
            for backbone in backbones:
                down_proj = nn.Sequential(
                    nn.Conv2d(backbone.num_channels, 128, kernel_size=5),
                    nn.Conv2d(128, 64, kernel_size=5),
                    nn.Conv2d(64, 32, kernel_size=5)
                )
                backbone_down_projs.append(down_proj)
            self.backbone_down_projs = nn.ModuleList(backbone_down_projs)

            mlp_in_dim = 768 * len(backbones) + state_dim
            self.mlp = mlp(input_dim=mlp_in_dim, hidden_dim=1024, output_dim=state_dim, hidden_depth=2)
        else:
            raise NotImplementedError

    def forward(self, qpos, image, env_state, actions=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        # Image observation features and position embeddings
        all_cam_features = []
        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[cam_id](image[:, cam_id])
            features = features[0] # take the last layer feature
            pos = pos[0] # not used
            all_cam_features.append(self.backbone_down_projs[cam_id](features))
        # flatten everything
        flattened_features = []
        for cam_feature in all_cam_features:
            flattened_features.append(cam_feature.reshape([bs, -1]))
        flattened_features = torch.cat(flattened_features, axis=1) # 768 each
        features = torch.cat([flattened_features, qpos], axis=1)
        a_hat = self.mlp(features)
        return a_hat


def mlp(input_dim, hidden_dim, output_dim, hidden_depth):
    if hidden_depth == 0:
        mods = [nn.Linear(input_dim, output_dim)]
    else:
        mods = [nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
        for i in range(hidden_depth - 1):
            mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        mods.append(nn.Linear(hidden_dim, output_dim))
    trunk = nn.Sequential(*mods)
    return trunk


def build_encoder(args):
    d_model = args.hidden_dim # 256
    dropout = args.dropout # 0.1
    nhead = args.nheads # 8
    dim_feedforward = args.dim_feedforward # 2048
    num_encoder_layers = args.enc_layers # 4 # TODO shared with VAE decoder
    normalize_before = args.pre_norm # False
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder


def drop_token(token, p):
    """Zero whole tokens (batch, hidden) with probability p per sample."""
    if p <= 0:
        return token
    keep = (torch.rand(token.shape[0], 1, device=token.device) >= p).to(token.dtype)
    return token * keep


def build(args):
    state_dim = args.state_dim

    # From state
    # backbone = None # from state for now, no need for conv nets
    # From image
    backbones = []
    backbone = build_backbone(args)
    backbones.append(backbone)

    transformer = build_transformer(args)

    encoder = build_encoder(args)

    model = DETRVAE(
        backbones,
        transformer,
        encoder,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        separate_tactile_token=getattr(args, 'separate_tactile_token', False),
        proprio_dropout=getattr(args, 'proprio_dropout', 0.0) or 0.0,
        tactile_dropout=getattr(args, 'tactile_dropout', 0.0) or 0.0,
        residual_tactile_dim=getattr(args, 'residual_tactile_dim', 0) or 0,
        plan_prefix_len=getattr(args, 'plan_prefix_len', 0) or 0,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model

def build_cnnmlp(args):
    state_dim = args.state_dim # TODO hardcode

    # From state
    # backbone = None # from state for now, no need for conv nets
    # From image
    backbones = []
    for _ in args.camera_names:
        backbone = build_backbone(args)
        backbones.append(backbone)

    model = CNNMLP(
        backbones,
        state_dim=state_dim,
        camera_names=args.camera_names,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model

