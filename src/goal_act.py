"""Model ⑪: ACT whose arm plan is conditioned on a predicted next-contact goal (structural conditioning). Same arguments as
imitate_episodes.py, plus GOAL_HEADS=<goal_heads.pt of analysis/next_contact/goal_heads.py>. Nothing in the existing model or
training code is edited: this file patches make_policy and the dataset at run time, like train_extra_episodes.py.

Arm plan of each hand, step k of the chunk (normalized units, qpos and actions share the statistics):
    a_k = a_raw_k + v * alpha_k * dq / std          a_raw_k = q_t + r_k  (the plain ACT output)
  * dq, v   goal heads (frozen; analysis/next_contact/goal_heads.py): dq = next firm-contact pose - current pose, v = probability
            that this hand has such a goal now. Input: the frozen ④ image features of the (augmented) image the policy sees,
            both arm poses, which hand. Never the gripper width or the touch, and no gripper rule switches v.
            Training: each sample of training episode i uses the head that was fitted WITHOUT i's fold (cross-fitted inside the
            100 demos, never true labels); validation / evaluation use the head fitted on all 100 demos.
  * alpha_k sigmoid(Linear(decoder output of step k)), per hand: how far along the goal the plan is at step k (learned).
  * r_k     residual of the plain ACT; penalized (L1, weight GOAL_RESID_WEIGHT = 0.1, fixed before training) only on samples
            whose hand has a goal by the automatic label at the sample start (open and a later firm contact exists).
The images are augmented exactly as for ④ (scene shift included: the shifted image and the relabelled pose go into the heads,
see test_goal_act.py for the check that the goal moves with the scene). Checkpoints: only epoch 16000, last and best are written.
The frozen ④ network is held outside the module tree: it is not trained, not in the state dict, not switched to train mode."""
import os, re, shutil, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis/next_contact'))
from goal_heads import Head  # noqa: E402

ARM = {'L': slice(0, 7), 'R': slice(9, 16)}
POSE = [*range(7), *range(9, 16)]
TEMPS = {'ss1': 1., 'ss5': 5.}
RESID_WEIGHT = float(os.environ.get('GOAL_RESID_WEIGHT', .1))


class Goal:
    """Frozen ④ features + goal heads. Not an nn.Module on purpose (kept out of the policy's parameters and state dict)."""

    def __init__(self, path, device):
        from attention_eval import load_policy
        info = torch.load(path, map_location='cpu', weights_only=False)
        self.path, self.rep, self.fold_of = str(path), info['rep'], info['fold']
        src = Path(info['src_ckpt'])
        self.src, _, _ = load_policy(src, device, state_transform=True)
        for q in self.src.parameters():
            q.requires_grad_(False)
        with np.load(src.with_name('dataset_stats.npz')) as s:
            self.mean = torch.as_tensor(s['qpos_mean'], dtype=torch.float32, device=device)
            self.std = torch.as_tensor(s['qpos_std'], dtype=torch.float32, device=device)
        self.heads = []
        for k in [*(f'fold{i}' for i in range(5)), 'full']:
            h = Head(info['dim']); h.load_state_dict(info['heads'][k]); h.to(device).eval()
            for q in h.parameters():
                q.requires_grad_(False)
            self.heads.append(h)
        self.device = device

    def fold_index(self, names):
        """Training episode names -> head index (the fold that left the episode out)."""
        return torch.tensor([self.fold_of[n] for n in names], device=self.device)

    @torch.no_grad()
    def image(self, normalized):
        """normalized: (B, 3, H, W) after image_input -> (B, dim of rep) frozen ④ features, as analysis/next_contact/probe.py."""
        self.src.eval()
        maps, _ = self.src.model.backbones[0](normalized)
        f = self.src.model.input_proj(maps[0]).float(); B, C, Hh, Ww = f.shape; flat = f.flatten(2); out = {}
        out['pool'] = torch.cat([flat.mean(2), flat.amax(2)], 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, Hh, device=f.device), torch.linspace(-1, 1, Ww, device=f.device), indexing='ij')
        for k, t in TEMPS.items():
            w = torch.softmax(flat / t, 2)
            out[k] = torch.cat([(w * xs.flatten()).sum(2), (w * ys.flatten()).sum(2)], 1)
        return torch.cat([out[k] for k in self.rep.split('+')], 1)

    @torch.no_grad()
    def predict(self, img, qpos, head):
        """img (B, dim), qpos (B, >=216) normalized, head (B,) index 0..5 -> dq (B, 2, 7) rad, v (B, 2) in [0, 1]; hand order L, R."""
        pose = qpos[:, :len(self.mean)].float() * self.std + self.mean
        pose = pose[:, POSE]; B = len(pose); dq, v = [], []
        for h, side in enumerate('LR'):
            hand = torch.zeros(B, 2, device=pose.device); hand[:, h] = 1
            x = torch.cat([img, pose, hand], 1)
            outs = [m(x) for m in self.heads]
            d = torch.stack([o[0] for o in outs], 1)[torch.arange(B), head]; l = torch.stack([o[1] for o in outs], 1)[torch.arange(B), head]
            dq.append(d); v.append(torch.sigmoid(l))
        return torch.stack(dq, 1), torch.stack(v, 1)


def install(policy, goal, action_std):
    """Add alpha_head to the DETR model (so it is in the state dict) and the hooks that make a_k = a_raw_k + v alpha_k dq / std."""
    net = policy.model
    net.alpha_head = nn.Linear(net.action_head.in_features, 2)
    nn.init.zeros_(net.alpha_head.weight); nn.init.zeros_(net.alpha_head.bias)          # alpha = 0.5 at the start
    net._goal, net._goal_ctx, net._goal_img, net._goal_override, net._goal_last = goal, {}, None, None, {}
    std = torch.as_tensor(action_std, dtype=torch.float32)

    def pre(module, args, kwargs):
        qpos, image = args[0], args[1]
        if module._goal_override is not None:                                   # goal-swap test: (dq, v) given from outside
            dq, v = module._goal_override
        else:
            img = module._goal_img if module._goal_img is not None else goal.image(image[:, 0])
            head = module._goal_ctx.get('head')
            head = torch.full((len(qpos),), 5, device=qpos.device) if head is None else head
            dq, v = goal.predict(img, qpos, head)
        module._goal_last = dict(qpos=qpos, dq=dq, v=v)

    def post(module, inputs, out):
        hs, = inputs; g = net._goal_last
        alpha = torch.sigmoid(net.alpha_head(hs))                               # (B, steps, 2)
        s = std.to(out.device); add = torch.zeros_like(out)
        for h, side in enumerate('LR'):
            add[..., ARM[side]] = g['v'][:, h, None, None] * alpha[..., h:h + 1] * (g['dq'][:, h, None, :] / s[ARM[side]])
        g['raw'], g['alpha'] = out, alpha
        return out + add

    net.register_forward_pre_hook(pre, with_kwargs=True)
    net.action_head.register_forward_hook(post)
    return net.alpha_head


def residual_penalty(net, is_pad, v_label):
    """L1 of r_k = a_raw_k - q_t on the arm channels of the hands that have a goal (v_label (B, 2) 0/1), valid steps only."""
    g = net._goal_last; raw, q = g['raw'], g['qpos']; valid = (~is_pad).float(); tot, cnt = raw.new_zeros(()), raw.new_zeros(())
    for h, side in enumerate('LR'):
        r = (raw[..., ARM[side]] - q[:, None, ARM[side]]).abs().mean(-1)          # (B, steps)
        m = valid * v_label[:, h, None]
        tot, cnt = tot + (r * m).sum(), cnt + m.sum()
    return tot / cnt.clamp_min(1)


def make_goal_policy(config):
    from policy import ACTPolicy

    class GoalACTPolicy(ACTPolicy):
        def __call__(self, qpos, image, actions=None, is_pad=None, episode=None, v_label=None, **kw):
            net = self.model
            net._goal_ctx = {'head': None}
            if episode is not None:
                ep = episode.to(qpos.device)
                head = torch.full_like(ep, 5)
                train = ep >= 0
                head[train] = self.fold_lookup.to(ep.device)[ep[train]]
                net._goal_ctx = {'head': head}
            out = super().__call__(qpos, image, actions, is_pad, **kw)
            if actions is not None and v_label is not None:
                pen = residual_penalty(net, is_pad[:, :net.num_queries], v_label.to(qpos.device).float())
                out['goal_resid'] = pen
                out['goal_alpha'] = net._goal_last['alpha'].mean().detach()
                out['goal_v'] = net._goal_last['v'].mean().detach()
                out['loss'] = out['loss'] + RESID_WEIGHT * pen
            net._goal_ctx = {}
            return out

    path = Path(os.environ['GOAL_HEADS']).resolve()
    goal = Goal(path, config.get('device', 'cuda'))
    policy = GoalACTPolicy(config, model_argv=[])
    with np.load(Path(torch.load(path, weights_only=False)['src_ckpt']).with_name('dataset_stats.npz')) as s:
        std = s['action_std'][:policy.model.action_head.out_features]
    head = install(policy, goal, std)
    import csv
    names = [e['episode'] for e in csv.DictReader(open(os.path.join(config['dataset_dir'], 'train', 'episodes.csv')))]
    policy.fold_lookup = goal.fold_index(names).cpu()
    policy.optimizer.add_param_group({'params': list(head.parameters()), 'lr': config['lr']})
    if config.get('ckpt_dir'):
        shutil.copy(path, Path(config['ckpt_dir']) / 'goal_heads.pt')
    print(f'goal-conditioned arm plan: heads {path} ({goal.rep}), residual penalty weight {RESID_WEIGHT}')
    return policy


# ------------------------------------------------------------------ dataset: episode index and the goal label at the sample start
def goal_labels(dataset_dir, split):
    """(episodes, T, 2) 0/1: this hand is open and a later firm contact exists (analysis/next_contact/probe.py labels)."""
    sys.path[:0] = [str(ROOT / 'analysis/next_contact'), str(ROOT / 'analysis/reaim_diagnosis')]
    import diagnose as D, probe as P
    st = np.load(os.path.join(dataset_dir, split, 'robot_states.npy'), mmap_mode='r')
    L = np.diff(np.load(os.path.join(dataset_dir, split, 'episode_end.npy')), prepend=0)
    out = np.zeros((st.shape[0], st.shape[1], 2), np.float32)
    for i in range(st.shape[0]):
        S = np.asarray(st[i, :L[i]], np.float64)
        for h, side in enumerate('LR'):
            out[i, :L[i], h] = P.labels(S, side, D)[0] >= 0
    return out


def patch_dataset():
    import utils
    plain_init, plain_get = utils.EpisodicDataset.__init__, utils.EpisodicDataset.__getitem__

    def init(self, dataset_dir, camera_names, norm_stats, mode, *a, **k):
        plain_init(self, dataset_dir, camera_names, norm_stats, mode, *a, **k)
        self.goal_mode = mode
        self.goal_v = goal_labels(dataset_dir, mode) if mode == 'train' else None
        if self.goal_v is not None and len(self.goal_v) != len(self.lengths):
            raise ValueError('goal labels and episodes differ')

    def get(self, index):
        state = np.random.get_state()
        sample = plain_get(self, index)
        after = np.random.get_state(); np.random.set_state(state)
        start = np.random.randint(self.lengths[index] - 1)                    # the same draw as the first one of __getitem__
        np.random.set_state(after)
        extras = sample[4] if len(sample) > 4 else {}
        train = self.goal_v is not None
        extras = dict(extras, episode=torch.tensor(index if train else -1),
                      v_label=torch.from_numpy(self.goal_v[index, start]) if train else torch.zeros(2))
        return (*sample[:4], extras)

    utils.EpisodicDataset.__init__, utils.EpisodicDataset.__getitem__ = init, get


def keep_few_checkpoints(keep_epoch=16000):
    """torch.save in the training script: write epoch keep_epoch, policy_last and (after it) the best; skip the other epochs."""
    plain = torch.save
    state = {'last': False}

    def save(obj, path, *a, **k):
        p = str(path); m = re.search(r'policy_epoch_(\d+)_seed', p)
        if 'policy_last' in p:
            state['last'] = True
        elif m and int(m.group(1)) != keep_epoch and not state['last']:
            return None
        return plain(obj, path, *a, **k)

    return save


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'src'))
    import imitate_episodes
    patch_dataset()
    plain_make = imitate_episodes.make_policy
    imitate_episodes.make_policy = lambda cls, config: make_goal_policy(config) if cls == 'ACT' else plain_make(cls, config)
    torch.save = keep_few_checkpoints()      # the training script calls torch.save through the torch module
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
