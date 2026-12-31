"""ACT whose arm outputs get only a few touch features per gripper; the gripper outputs keep the full 180-channel touch.
Built on the hand split ⑬ (modality_split_act.py: the tactile token is invisible to every other token and to the arm outputs)
plus one token per gripper that every output sees (the residual-token slot of detr_vae.py). Nothing in the existing model or
training code is edited; everything is patched at run time, and only when this file is run. Criteria and results:
analysis/arm_touch_features/README.md.

Features of one gripper (left first, then right), from its 90 touch channels:
  smoothing with past frames only (StateFilter of rt_control_ACT_xela.py / residual_tactile.causal_savgol)
  -> minus the mean of the first BASELINE frames of the episode (before frame BASELINE: of the frames so far)
  -> minus the empty-close pattern (tactile_empty_pattern.py)         = contact c
  -> strength |c|, and the projection of c on k principal directions
  -> standardised.
k = ARM_TOUCH_PCS: 4 (features: 4 + strength) or 0 (strength only). The principal directions (uncentred, all frames; no stage or
hold rule), means and standard deviations come from the train split only and are saved in <ckpt folder>/residual_tactile/arm_touch.npz.
Training split, k > 0: per sample and gripper the taxels of c are scaled by log-normal factors (sd JITTER_SD, x y z together) and
|c| is restored before the projection (as tactile_augment.taxel_sd), so where the pad is touched varies and the strength does not.
Its random numbers come from their own generator: the samples and the other augmentations are drawn as without it.

  python src/arm_touch_act.py fit OUT_FOLDER K          features of the train split -> OUT_FOLDER/arm_touch.npz
  python src/arm_touch_act.py <imitate_episodes arguments> --residual_tactile OUT_FOLDER
Robot: call `ArmTouchFeatures(folder).online()` once per run and feed it every filtered 216-d state from the first one."""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from residual_tactile import load_demos  # noqa: E402

FILE, MARKER = 'arm_touch.npz', 'arm_touch.json'
SIDES = {'left': slice(126, 216), 'right': slice(36, 126)}      # order of the two tokens
BASELINE, JITTER_SD, TAXELS = 5, 1.0, 30


def remove_pattern(d, u):
    return d - (d @ u)[..., None] * u


def raw_contact(states, patterns):
    """(T, 216) smoothed states from the first frame -> contact (T, 2, 90), left then right. Causal."""
    x = np.asarray(states, dtype=np.float64)
    out = []
    for side, channels in SIDES.items():
        touch = x[:, channels]
        head = np.cumsum(touch[:BASELINE], 0) / np.arange(1, len(touch[:BASELINE]) + 1)[:, None]
        base = np.concatenate([head, np.repeat(head[-1:], max(len(touch) - BASELINE, 0), 0)])
        out.append(remove_pattern(touch - base, patterns[side]))
    return np.stack(out, 1)


def jitter(c, sd, rng):
    """(90,) contact -> the same strength at randomly reweighted places."""
    q = (c.reshape(TAXELS, 3) * np.exp(rng.normal(0., sd, (TAXELS, 1)))).reshape(-1)
    n = np.linalg.norm(q)
    return q * (np.linalg.norm(c) / n) if n > 0 else c


class ArmTouchFeatures:
    """Stands in for residual_tactile.ResidualTactileFeatures (feature_dim, episode, split)."""

    def __init__(self, folder, device=None):
        with np.load(Path(folder) / FILE) as f:
            self.k = int(f['k'])
            self.patterns = {s: f[f'{s}_u'] for s in SIDES}
            self.V = np.stack([f[f'{s}_V'] for s in SIDES])         # (2, k, 90)
            self.mean, self.std = f['mean'], f['std']               # (2, k + 1)
            self.jitter_sd = float(f['jitter_sd'])
        self.feature_dim = self.k + 1
        self.contacts = {}

    def encode(self, c, rng=None):
        """(..., 2, 90) contact -> (..., 2 (k + 1)) standardised features. rng: jitter one (2, 90) contact."""
        strength = np.linalg.norm(c, axis=-1)[..., None]
        if rng is not None and self.k:
            c = np.stack([jitter(side, self.jitter_sd, rng) for side in c])
        f = np.concatenate([np.einsum('...sc,skc->...sk', c, self.V), strength], -1)
        return ((f - self.mean) / self.std).reshape(*c.shape[:-2], -1).astype(np.float32)

    def contact(self, states):
        return raw_contact(states, self.patterns)

    def episode(self, states, name=None):
        return self.encode(self.contact(states))

    def split(self, dataset_dir, split):
        demos = load_demos(dataset_dir, split)
        self.contacts[split] = [self.contact(s) for _, s in demos]
        return {name.split('/', 1)[1]: self.encode(c) for (name, _), c in zip(demos, self.contacts[split])}

    def online(self):
        """Stateful encoder of one robot run: call with each filtered state (216,), first state first."""
        head = []

        def step(state):
            x = np.asarray(state, dtype=np.float64)
            if len(head) < BASELINE:
                head.append(x)
            d = x - np.mean(head, 0)
            return self.encode(np.stack([remove_pattern(d[sl], self.patterns[s]) for s, sl in SIDES.items()]))
        return step


def fit(out, k, dataset_dir='dataset/prepro_data/sock_regrasping_dataset_v4_rgb', pattern='log/tactile_empty_pattern/both.npz'):
    with np.load(ROOT / pattern) as f:
        patterns = {s: f[f'{s}_u'].astype(np.float64) for s in SIDES}
    demos = load_demos(ROOT / dataset_dir, 'train')
    c = np.concatenate([raw_contact(s, patterns) for _, s in demos])                  # (N, 2, 90)
    V = []
    for i in range(2):
        w, v = np.linalg.eigh(c[:, i].T @ c[:, i]); v = v[:, ::-1].T
        V.append(v[:k] * np.sign(v[np.arange(90), np.abs(v).argmax(1)])[:k, None])
    V = np.stack(V)
    f = np.concatenate([np.einsum('nsc,skc->nsk', c, V), np.linalg.norm(c, axis=-1)[..., None]], -1)
    share = [float(((c[:, i] @ V[i].T) ** 2).sum() / (c[:, i] ** 2).sum()) for i in range(2)]
    meta = dict(k=k, episodes=len(demos), frames=len(c), share_left_right=share, pattern=pattern, dataset=dataset_dir, split='train', jitter_sd=JITTER_SD, baseline=BASELINE)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / FILE, k=k, jitter_sd=JITTER_SD, mean=f.mean(0), std=f.std(0), meta=json.dumps(meta),
             **{f'{s}_u': patterns[s] for s in SIDES}, **{f'{s}_V': V[i] for i, s in enumerate(SIDES)})
    print(out / FILE, meta)


def install(net):
    """The hand split of ⑬ on a net with the two feature tokens: tokens [latent, proprio, tactile, left, right] + image."""
    import modality_split_act as M
    dim = net.residual_tactile_dim
    if not dim:
        raise ValueError('the arm-touch model needs the two feature tokens')
    net.residual_tactile_dim = 0        # modality_split_act refuses feature tokens; they come after its blocked token (2)
    try:
        M.install(net, 'hand')
    finally:
        net.residual_tactile_dim = dim
    return net


def make_arm_touch_policy(config):
    from policy import ACTPolicy
    policy = ACTPolicy(config, model_argv=[])
    install(policy.model)
    if config.get('ckpt_dir'):
        Path(config['ckpt_dir'], MARKER).write_text(json.dumps(dict(feature_dim=config['residual_tactile_dim'], split='hand')))
    print(f"arm outputs see {config['residual_tactile_dim']} touch features per gripper, not the tactile token")
    return policy


def load_arm_touch_policy(ckpt, device):
    """-> model, config, features. Strict load."""
    import torch, yaml
    ckpt = Path(ckpt)
    if not ckpt.with_name(MARKER).is_file():
        raise ValueError(f'{ckpt}: not an arm-touch model')
    config = yaml.safe_load(ckpt.with_name('config.yaml').read_text())
    model = make_arm_touch_policy(dict(config, device=device, pretrained_backbone=False, ckpt_dir=None))
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    return model.to(device).eval(), config, ArmTouchFeatures(ckpt.with_name('residual_tactile'))


_jitter = {}


def policy_state(self, observed, index, step):
    """EpisodicDataset.policy_state with the jittered features for a training sample."""
    out = _jitter['plain'](self, observed, index, step)
    features = _jitter['features']
    if self.mode != 'train' or out.ndim != 1 or not features.k:
        return out
    if _jitter.get('pid') != os.getpid():       # one generator per loader worker; reading the seed draws nothing
        import torch
        _jitter.update(pid=os.getpid(), rng=np.random.default_rng([torch.initial_seed() % 2 ** 63, 7]))
    out[-2 * features.feature_dim:] = features.encode(features.contacts['train'][index][step], _jitter['rng'])
    return out


def patch_training():
    import torch, imitate_episodes, utils
    from goal_act import keep_few_checkpoints

    def make_features(folder, device=None):
        _jitter['features'] = f = ArmTouchFeatures(folder) if 'features' not in _jitter else _jitter['features']
        return f

    _jitter['plain'] = utils.EpisodicDataset.policy_state
    utils.EpisodicDataset.policy_state = policy_state
    imitate_episodes.ResidualTactileFeatures = make_features
    plain_make = imitate_episodes.make_policy
    imitate_episodes.make_policy = lambda cls, config: make_arm_touch_policy(config) if cls == 'ACT' else plain_make(cls, config)
    torch.save = keep_few_checkpoints(int(os.environ.get('KEEP_EPOCH', 16000)))
    if '--wandb' in sys.argv:       # imitate_episodes logs scalars only; add the group and what differs from ④
        import wandb
        plain_init = wandb.init

        def init(config=None, **kw):
            f = _jitter['features']
            with np.load(Path(config['ckpt_dir']) / 'residual_tactile' / FILE) as z:
                meta = json.loads(str(z['meta']))
            extra = dict(arm_touch='pc+strength' if f.k else 'strength', arm_touch_pcs=f.k, arm_touch_dim_per_gripper=f.feature_dim,
                         arm_touch_jitter_sd=f.jitter_sd if f.k else 0.0, arm_touch_fit=meta, dataset_version='sock_regrasping_dataset_v4_rgb',
                         base_model='off_nogeom_noattn/20261222_0027_24', lr_schedule='constant',
                         difference_to_base='arm outputs see only the touch features (tactile token masked); two feature tokens added')
            return plain_init(config={**config, **extra}, group=os.environ.get('WANDB_RUN_GROUP'), **kw)
        wandb.init = init
    return imitate_episodes


if __name__ == '__main__':
    if sys.argv[1:2] == ['fit']:
        fit(sys.argv[2], int(sys.argv[3]))
    else:
        module = patch_training()
        module.main(vars(module.training_parser().parse_args()))
