"""Checks of src/goal_act.py (model ⑪) before any training.
  python test_goal_act.py unit               random goal heads: labels at the sample start, hook arithmetic, v = 0 gives the plain ACT,
                                             gradients, state dict, checkpoint filter
  python test_goal_act.py shift <heads.pt>   the real heads under scene shift: a free arm's predicted goal must move by about
                                             K @ shift (as the relabelled targets do), a holding arm's goal must not jump"""
import os, sys, tempfile
from pathlib import Path
import numpy as np, torch, yaml
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(HERE)]
CK4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'


def config():
    c = yaml.safe_load(CK4.with_name('config.yaml').read_text())
    return dict(c, device='cuda', pretrained_backbone=False, ckpt_dir=None)


def stats():
    with np.load(CK4.with_name('dataset_stats.npz')) as s:
        return {k: s[k] for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')}


def dataset(shift_p=.5):
    import utils
    from scene_shift import SceneShift, SceneShiftConfig
    c = config()
    return utils.EpisodicDataset(str(DATA), c['camera_names'], stats(), 'train', action_horizon=50,
                                 scene_shift=SceneShift(SceneShiftConfig(p=shift_p), str(DATA)))


def fake_heads(path):
    import csv
    from goal_heads import Head
    names = [e['episode'] for e in csv.DictReader((DATA / 'train/episodes.csv').open())]
    torch.manual_seed(0); heads = {}
    for k in [*(f'fold{i}' for i in range(5)), 'full']:
        h = Head(1024 + 16); [torch.nn.init.normal_(q, 0, .05) for q in h.net.parameters()]; heads[k] = h.state_dict()
    torch.save(dict(heads=heads, fold={n: i % 5 for i, n in enumerate(names)}, rep='pool', src_ckpt=str(CK4), weight_decay=0, cv={}, dim=1024 + 16, pose=None), path)


def unit():
    import goal_act as G
    from attention_eval import load_policy
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))); fake_heads(tmp / 'h.pt'); os.environ['GOAL_HEADS'] = str(tmp / 'h.pt')
    G.patch_dataset(); ds = dataset()
    ok = 0
    for i in (0, 7, 42):                                  # 1. labels and episode index of the sample start
        np.random.seed(i); s = ds[i]; np.random.seed(i); start = np.random.randint(ds.lengths[i] - 1)
        assert int(s[4]['episode']) == i and np.array_equal(s[4]['v_label'].numpy(), ds.goal_v[i, start]); ok += 1
    print('1. episode index and goal label at the sample start: ok', ok, '/ 3;  labelled share of frames L/R',
          [round(float(ds.goal_v[..., h][np.arange(ds.goal_v.shape[1])[None] < ds.lengths[:, None]].mean()), 3) for h in (0, 1)])
    pol = G.make_goal_policy(config()); pol.cuda()
    sd = torch.load(CK4, map_location='cpu', weights_only=True)
    missing, unexpected = pol.load_state_dict(sd, strict=False)
    assert set(missing) == {'model.alpha_head.weight', 'model.alpha_head.bias'} and not unexpected, (missing, unexpected)
    print('2. state dict = ④ + alpha_head only:', missing)
    ref, _, _ = load_policy(CK4, 'cuda', state_transform=True)
    batch = [ds[i] for i in (3, 11, 25, 60)]
    img = torch.stack([b[0] for b in batch]).cuda(); q = torch.stack([b[1] for b in batch]).cuda()
    pol.eval(); net = pol.model
    with torch.no_grad():
        B = len(q); net._goal_override = (torch.randn(B, 2, 7, device='cuda') * .2, torch.zeros(B, 2, device='cuda'))
        a = pol(q, img); b = ref(q, img)
        print('3. v = 0 -> plain ACT with the same weights: max |diff| %.2e' % (a - b).abs().max())
        assert (a - b).abs().max() < 1e-4
        dq, v = torch.randn(B, 2, 7, device='cuda') * .2, torch.rand(B, 2, device='cuda'); net._goal_override = (dq, v)
        a = pol(q, img); g = net._goal_last; std = torch.as_tensor(stats()['action_std'], device='cuda', dtype=torch.float32)
        exp = g['raw'].clone()
        for h, side in enumerate('LR'):
            exp[..., G.ARM[side]] += v[:, h, None, None] * g['alpha'][..., h:h + 1] * dq[:, h, None] / std[G.ARM[side]]
        print('4. a = a_raw + v alpha dq / std on the arm channels only: max |diff| %.2e; other channels changed: %s' % ((a - exp).abs().max(), bool((a - g['raw'])[..., [7, 8, *range(16, a.shape[-1])]].abs().max() > 0)))
        assert (a - exp).abs().max() < 1e-5
        net._goal_override = None
        a = pol(q, img); print('5. heads from the image (full head): dq rms %.3f rad, v %s' % (net._goal_last['dq'].pow(2).mean().sqrt(), net._goal_last['v'].mean(0).cpu().numpy().round(2)))
    pol.train(); x = [torch.stack([b[j] for b in batch]).cuda() for j in range(4)]
    ex = {k: torch.stack([b[4][k] for b in batch]).cuda() for k in ('episode', 'v_label')}
    out = pol(x[1], x[0], x[2], x[3], **ex); out["loss"].backward()
    gh = net.alpha_head.weight.grad.abs().sum().item(); src_grad = any(p.grad is not None for p in net._goal.src.parameters())
    print('6. training forward: loss %.3f, goal_resid %.3f, alpha %.2f, v %.2f; alpha_head grad %.3g; frozen ④ grads: %s; ④ in train mode: %s; optimizer groups %d'
          % (out['loss'], out['goal_resid'], out['goal_alpha'], out['goal_v'], gh, src_grad, net._goal.src.training, len(pol.optimizer.param_groups)))
    assert gh > 0 and not src_grad and not net._goal.src.training
    heads = net._goal_ctx
    save = G.keep_few_checkpoints(); kept = []
    for p in ['policy_epoch_1000_seed_0.ckpt', 'policy_epoch_16000_seed_0.ckpt', 'policy_last.ckpt', 'policy_epoch_15321_seed_0.ckpt', 'policy_best.ckpt']:
        if save({'a': 1}, tmp / p) is None and (tmp / p).exists(): kept.append(p)
    print('7. checkpoints written:', sorted(f.name for f in tmp.glob('policy*')))
    assert sorted(f.name for f in tmp.glob('policy*')) == ['policy_best.ckpt', 'policy_epoch_15321_seed_0.ckpt', 'policy_epoch_16000_seed_0.ckpt', 'policy_last.ckpt']
    print('all unit checks passed')


def shift(path):
    """Scene shift equivariance of the real heads (no training)."""
    import goal_act as G, utils
    from scene_shift import SceneShift, SceneShiftConfig
    os.environ['GOAL_HEADS'] = str(Path(path).resolve())
    goal = G.Goal(Path(path).resolve(), 'cuda'); ss = SceneShift(SceneShiftConfig(p=1.), str(DATA)); ds = dataset(1.)
    st = stats(); cam = config()['camera_names'][0]; rng = np.random.RandomState(0); rows = []
    norm = goal.src.image_input
    for i in rng.permutation(len(ds.lengths))[:40]:
        L = ds.lengths[i]; J = np.asarray(ds.joints[i, :L])
        for t in rng.randint(0, L - 1, 6):
            plan = ss.plan(J, t, rng)
            if plan is None: continue
            sh, holding, free = plan; o2, _ = ss.relabel(J[t], J[t + 1:t + 2], sh, holding, free)
            img = np.array(ds.images[cam][i, t]); W = img.shape[1]
            masks = {r: utils.unpack(m[i, t], W).numpy() for r, m in ds.region_masks[cam].items()}
            img2, _ = ss.edit(img, masks, sh, holding)
            ims = torch.from_numpy(np.stack([img, img2])).permute(0, 3, 1, 2).float().div(255).cuda()
            qs = torch.as_tensor((np.stack([J[t], o2]) - st['qpos_mean']) / st['qpos_std'], dtype=torch.float32, device='cuda')
            f = goal.image(norm(ims)); dq, v = goal.predict(f, qs, torch.full((2,), 5, device='cuda')); dq, v = dq.cpu().numpy(), v.cpu().numpy()
            for h, (side, arm) in enumerate((('L', 'left'), ('R', 'right'))):
                s = G.ARM[side]; g0, g1 = J[t, s] + dq[0, h], o2[s] + dq[1, h]; want = ss.K[arm] @ sh; got = g1 - g0
                rows.append(dict(ep=int(i), t=int(t), side=side, state='holding' if arm in holding else 'free', v=float(v[0, h]),
                                 want=float(np.linalg.norm(want)), gain=float(got @ want / (want @ want + 1e-12)), cos=float(got @ want / (np.linalg.norm(got) * np.linalg.norm(want) + 1e-12)),
                                 err_deg=float(np.rad2deg(np.sqrt(((got - want) ** 2).mean()))), noshift_err_deg=float(np.rad2deg(np.sqrt((want ** 2).mean())))))
    import pandas as pd
    d = pd.DataFrame(rows); out = HERE / 'out'; out.mkdir(exist_ok=True); d.to_csv(out / 'goal_shift_check.csv', index=False, float_format='%.4g')
    print(d.groupby('state').agg(n=('gain', 'size'), gain_median=('gain', 'median'), cos_median=('cos', 'median'), err_deg=('err_deg', 'median'), err_if_goal_ignored_shift=('noshift_err_deg', 'median'), v=('v', 'mean')).round(2).to_string())
    print('consistent if, for free arms, gain ~ 1 and the error is clearly below the error of a goal that ignores the shift; holding arms: the goal moves with the scene too (K @ shift), gain ~ 1')


if __name__ == '__main__':
    torch.set_num_threads(3)
    {'unit': unit, 'shift': lambda: shift(sys.argv[2])}[sys.argv[1]]()
