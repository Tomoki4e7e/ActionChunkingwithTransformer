import math

import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from detr.main import build_ACT_model_and_optimizer, build_CNNMLP_model_and_optimizer
from geometry_target import GEOM_DIM
from image_input import ACTImageInput
import IPython
e = IPython.embed

class GeometryHead(nn.Module):
    """Garment geometry from image tokens: a few learned queries attend over the tokens (keys carry the
    sine position embedding, so the pooled result can encode where things are), then an MLP regresses
    the targets of geometry_target.py for every camera."""

    def __init__(self, dim, out_dim, queries=4, heads=8, hidden=256):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(queries * dim), nn.Linear(queries * dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, out_dim))

    def forward(self, tokens, pos):
        """tokens (B, N, dim), pos (1 or B, N, dim) -> (B, out_dim)."""
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attn(queries, tokens + pos, tokens, need_weights=False)
        return self.mlp(pooled.flatten(1))


class ACTPolicy(nn.Module):
    def __init__(self, args_override, *, model_argv=None):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override, model_argv)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.image_input = ACTImageInput(args_override)
        print(f'KL Weight {self.kl_weight}')
        # D-2 attention guidance: the cross-attention of decoder layer 1 (the only layer whose output
        # reaches the action head) is read with gradients through a forward hook.
        self.attn_guide_weight = args_override.get('attn_guide_weight', 0.0)
        self.attn_guide_goal = args_override.get('attn_guide_goal', 0.5)
        self.attn_guide_min_cover = args_override.get('attn_guide_min_cover', 0.1)
        self._decoder_attn = None
        if self.attn_guide_weight > 0:
            self.model.transformer.decoder.layers[0].multihead_attn.register_forward_hook(self._keep_attention)
        # Auxiliary geometry loss (geometry_target.py): the head reads the image tokens through forward hooks,
        # either the projected backbone features (image only) or the transformer-encoder output for them.
        self.geom_aux_weight = args_override.get('geom_aux_weight', 0.0) or 0.0
        self.geom_aux_source = args_override.get('geom_aux_source', 'backbone') or 'backbone'
        self._capture = False
        self._tokens, self._pos, self._memory = [], [], None
        # Plan prefix (detr_vae.py): in training the first d steps of the teacher chunk are given as the plan in
        # execution, d = 0 with probability plan_prefix_drop (the chunk then has to come from the observation alone),
        # else uniform in 1..plan_prefix_len. The loss is the usual L1 over the whole chunk.
        self.plan_prefix_len = self.model.plan_prefix_len
        self.plan_prefix_drop = args_override.get('plan_prefix_drop', 0.3)
        if self.plan_prefix_len and not 0 <= self.plan_prefix_drop <= 1:
            raise ValueError(f'plan_prefix_drop must be in [0, 1], got {self.plan_prefix_drop}')
        if self.geom_aux_weight > 0:
            if self.model.backbones is None:
                raise ValueError('--geom_aux_weight needs a camera ACT')
            if self.geom_aux_source not in ('backbone', 'memory'):
                raise ValueError(f'geom_aux_source must be backbone or memory, got {self.geom_aux_source}')
            dim = self.model.transformer.d_model
            self.geom_head = GeometryHead(dim, GEOM_DIM * len(self.model.camera_names))
            self.model.input_proj.register_forward_hook(self._keep_tokens)
            self.model.backbones[0].register_forward_hook(self._keep_pos)
            if self.geom_aux_source == 'memory':
                self.model.transformer.encoder.register_forward_hook(self._keep_memory)
            # The DETR optimizer only holds the model's parameters; the head learns at the transformer lr.
            self.optimizer.add_param_group({'params': list(self.geom_head.parameters()),
                                            'lr': args_override['lr']})

    def _keep_tokens(self, module, inputs, output):
        if self._capture:
            self._tokens.append(output)  # (B, dim, h, w) per camera

    def _keep_pos(self, module, inputs, output):
        if self._capture:
            self._pos.append(output[1][0])  # (1, dim, h, w) per camera

    def _keep_memory(self, module, inputs, output):
        if self._capture:
            self._memory = output  # (prefix + tokens, B, dim)

    def geometry_prediction(self):
        """Geometry predicted from the image tokens captured in the last forward pass: (B, cams * GEOM_DIM)."""
        tokens = torch.cat(self._tokens, dim=3).flatten(2).transpose(1, 2)  # cameras side by side, as the model
        pos = torch.cat(self._pos, dim=3).flatten(2).transpose(1, 2)
        if self.geom_aux_source == 'memory':
            tokens = self._memory[-tokens.shape[1]:].transpose(0, 1)  # image tokens follow the prefix
        return self.geom_head(tokens, pos)

    def geometry_loss(self, target, valid, image_size):
        """Smooth L1 over the defined entries. target/valid: (B, cams, GEOM_DIM). Also the mean absolute
        error in pixels (x entries scaled by W/10, y entries by H/10) for monitoring."""
        pred = self.geometry_prediction().view_as(target)
        valid = valid.float()
        count = valid.sum().clamp_min(1)
        loss = (F.smooth_l1_loss(pred, target, beta=0.1, reduction='none') * valid).sum() / count
        height, width = image_size
        px = torch.tensor([width / 10, height / 10], device=target.device).repeat(GEOM_DIM // 2)
        err_px = ((pred - target).abs() * px * valid).sum() / count
        return loss, err_px.detach()

    def _keep_attention(self, module, inputs, output):
        self._decoder_attn = output[1] if self.training else None  # (batch, queries, memory), heads averaged

    def attention_guidance(self, target):
        """Hinge on the share of image attention inside the target tokens:
        relu(log(goal) - log(share)), averaged over samples and queries. target: (B, cams, h8, w8)
        coverage at 1/8 resolution; pooled to the backbone grid and concatenated along width like
        the camera features. Tokens covered at least attn_guide_min_cover count as target."""
        attn = self._decoder_attn
        batch, cams, height, width = target.shape
        grid_h, grid_w = math.ceil(height / 4), math.ceil(width / 4)  # 1/8 -> 1/32 (ResNet stride)
        cells = torch.cat([F.adaptive_avg_pool2d(target[:, c:c + 1], (grid_h, grid_w)) for c in range(cams)], dim=3)
        cells = (cells.flatten(1) >= self.attn_guide_min_cover).float()  # (B, tokens)
        tokens = cells.shape[1]
        if attn.shape[-1] < tokens:
            raise ValueError(f'Decoder memory has {attn.shape[-1]} tokens, fewer than {tokens} image tokens')
        image_attn = attn[..., -tokens:]  # Image tokens follow the [z, state, (tactile)] prefix.
        share = (image_attn * cells[:, None]).sum(-1) / image_attn.sum(-1).clamp_min(1e-8)
        loss = F.relu(math.log(self.attn_guide_goal) - torch.log(share.clamp_min(1e-6)))
        has_target = cells.sum(1) > 0
        loss = (loss.mean(1) * has_target).sum() / has_target.sum().clamp_min(1)
        return loss, share.mean().detach(), cells.mean().detach()

    def teacher_plan(self, actions, is_pad):
        """Plan prefix of a training sample: (plan (B, len, dim), valid (B, len)) from the teacher chunk."""
        steps, dim = self.plan_prefix_len, self.model.input_proj_plan.in_features
        given = torch.randint(1, steps + 1, (len(actions),), device=actions.device)
        given[torch.rand(len(actions), device=actions.device) < self.plan_prefix_drop] = 0
        valid = (torch.arange(steps, device=actions.device) < given[:, None]) & ~is_pad[:, :steps]
        return actions[:, :steps, :dim] * valid[..., None], valid

    def given_plan(self, plan, plan_valid, batch):
        """Inference: plan (B, n <= len, dim) normalized commands of the next n steps -> the model's (plan, valid)."""
        if plan is None:
            return {}
        if not self.plan_prefix_len:
            raise ValueError('This policy has no plan prefix tokens')
        steps, dim = self.plan_prefix_len, self.model.input_proj_plan.in_features
        if plan.ndim != 3 or plan.shape[0] != batch or plan.shape[1] > steps or plan.shape[2] != dim:
            raise ValueError(f'Expected plan (batch {batch}, at most {steps} steps, {dim}), got {tuple(plan.shape)}')
        valid = plan.new_ones(plan.shape[:2], dtype=torch.bool) if plan_valid is None else plan_valid.bool()
        if valid.shape != plan.shape[:2]:
            raise ValueError(f'Expected plan_valid {tuple(plan.shape[:2])}, got {tuple(valid.shape)}')
        full, full_valid = plan.new_zeros(batch, steps, dim), valid.new_zeros(batch, steps)
        full[:, :plan.shape[1]] = torch.where(valid[..., None], plan, torch.zeros_like(plan))
        full_valid[:, :plan.shape[1]] = valid
        return dict(plan=full, plan_valid=full_valid)

    def __call__(self, qpos, image, actions=None, is_pad=None, attn_target=None, geom_target=None, geom_valid=None,
                 plan=None, plan_valid=None):
        env_state = None
        image_size = image.shape[-2:]
        image = self.image_input(image)
        use_geometry = geom_target is not None and self.geom_aux_weight > 0 and self.training
        self._capture = use_geometry
        self._tokens, self._pos, self._memory = [], [], None
        if actions is not None: # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            teacher = {}
            if self.plan_prefix_len:
                teacher['plan'], teacher['plan_valid'] = self.teacher_plan(actions, is_pad)
            a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad, **teacher)
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            valid = ~is_pad.unsqueeze(-1)
            l1 = (all_l1 * valid).sum() / (valid.sum().clamp_min(1) * actions.shape[-1])
            loss_dict['l1'] = l1
            if self.plan_prefix_len:
                # monitoring: the steps without a given plan (comparable with a policy without the prefix) and the
                # command channels of the steps with one (how closely the chunk continues the plan)
                free = valid.clone()
                free[:, :self.plan_prefix_len] &= ~teacher['plan_valid'].unsqueeze(-1)
                loss_dict['l1_free'] = ((all_l1 * free).sum() / (free.sum().clamp_min(1) * actions.shape[-1])).detach()
                dim = teacher['plan'].shape[-1]
                given = all_l1[:, :self.plan_prefix_len, :dim] * teacher['plan_valid'].unsqueeze(-1)
                loss_dict['l1_plan'] = (given.sum() / (teacher['plan_valid'].sum().clamp_min(1) * dim)).detach()
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
            if attn_target is not None and self.attn_guide_weight > 0 and self.training:
                guide, share, area = self.attention_guidance(attn_target)
                loss_dict['attn_guide'] = guide
                loss_dict['attn_target_share'] = share  # monitoring: image attention inside target
                loss_dict['attn_target_area'] = area    # monitoring: token share of the target
                loss_dict['loss'] = loss_dict['loss'] + self.attn_guide_weight * guide
            if use_geometry:
                geom, err_px = self.geometry_loss(geom_target, geom_valid, image_size)
                loss_dict['geom_aux'] = geom
                loss_dict['geom_err_px'] = err_px  # monitoring: mean absolute error in pixels
                loss_dict['loss'] = loss_dict['loss'] + self.geom_aux_weight * geom
            self._capture = False
            self._tokens, self._pos, self._memory = [], [], None
            return loss_dict
        else: # inference time
            # import ipdb;ipdb.set_trace()
            a_hat, _, (_, _) = self.model(qpos, image, env_state, **self.given_plan(plan, plan_valid, len(qpos)))
            return a_hat

    @torch.inference_mode()
    def predict_chunk(self, qpos, image, latent_sample=None, plan=None, plan_valid=None):
        if self.training:
            raise ValueError('Call eval() before predicting action chunks')
        chunk, _, _ = self.model(qpos, self.image_input(image), None, latent_sample=latent_sample,
                                 **self.given_plan(plan, plan_valid, len(qpos)))
        return chunk

    @torch.inference_mode()
    def sample_action_chunks(self, qpos, image, num_samples, candidate_batch_size=None):
        """Sample the prior for one snapshot, expanding only the batch axis."""
        if self.training or qpos.shape[0] != 1 or image.shape[0] != 1:
            raise ValueError('Sampling requires eval mode and one observation')
        batch_size = num_samples if candidate_batch_size is None else candidate_batch_size
        if num_samples < 2 or batch_size < 1:
            raise ValueError('Expected at least two samples and a positive candidate batch size')
        image = self.image_input(image)
        z = torch.randn(num_samples, self.model.latent_dim, device=qpos.device,
                        dtype=self.model.latent_out_proj.weight.dtype)
        chunks = []
        for latent in z.split(batch_size):
            n = len(latent)
            chunk, _, _ = self.model(qpos.expand(n, *qpos.shape[1:]),
                                     image.expand(n, *image.shape[1:]), None, latent_sample=latent)
            chunks.append(chunk)
        return torch.cat(chunks)

    def configure_optimizers(self):
        return self.optimizer


class CNNMLPPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_CNNMLP_model_and_optimizer(args_override)
        self.model = model # decoder
        self.optimizer = optimizer

    def __call__(self, qpos, image, actions=None, is_pad=None):
        env_state = None # TODO
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, 0]
            a_hat = self.model(qpos, image, env_state, actions)
            mse = F.mse_loss(actions, a_hat)
            loss_dict = dict()
            loss_dict['mse'] = mse
            loss_dict['loss'] = loss_dict['mse']
            return loss_dict
        else: # inference time
            a_hat = self.model(qpos, image, env_state) # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld
