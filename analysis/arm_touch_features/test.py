"""src/arm_touch_act.py の試験（漏れ、勾配、特徴の計算、揺らし、④と同じサンプル列）。 python test.py -> out/test.txt"""
import os, sys, pickle; sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '3'
from pathlib import Path
import numpy as np, torch, yaml
torch.set_num_threads(3)
AT = Path(__file__).resolve().parent; ROOT = AT.parents[1]; os.chdir(ROOT); sys.path[:0] = [str(ROOT / 'src')]
import arm_touch_act as A, utils, imitate_episodes as IE
from residual_tactile import load_demos
from tactile_augment import parse_tactile_aug
from tactile_empty_pattern import EmptyPattern
from scene_shift import SceneShift, parse_scene_shift
C4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'; DS = 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
lines, res = [], []
def ok(c, m): c = bool(c); res.append(c); lines.append(('合格 ' if c else '不合格 ') + m); print(lines[-1], flush=True)
arm, rest = [*range(7), *range(9, 16)], [i for i in range(216) if i not in [*range(7), *range(9, 16)]]; grip = [7, 16]
cfg = yaml.safe_load(C4.with_name('config.yaml').read_text()); w4 = torch.load(C4, map_location='cpu', weights_only=True); D = 'cuda'
demos = load_demos(DS, 'test', 2); EP = EmptyPattern(C4.with_name('tactile_empty_pattern.npz'))
for name in ('pc4', 's1'):
    F = A.ArmTouchFeatures(ROOT / 'log/arm_touch_features' / name); n = F.feature_dim
    torch.manual_seed(0); p = A.make_arm_touch_policy(dict(cfg, residual_tactile_dim=n, device=D, pretrained_backbone=False, ckpt_dir=None))
    miss, un = p.load_state_dict(w4, strict=False); p.to(D).eval()
    ok(not un and sorted(miss) == sorted(k for k in p.state_dict() if 'residual' in k), f'{name}: ④の重みに足されたのは特徴のトークンだけ（{len(miss)}個）')
    B = 4; q = torch.randn(B, 216 + 2 * n, device=D); img = torch.rand(B, 1, 3, 240, 320, device=D); q2 = q.clone(); q2[:, 36:216] = 3 * torch.randn(B, 180, device=D); q3 = q.clone(); q3[:, 216:] += torch.randn(B, 2 * n, device=D)
    mx = lambda a, b, c: (a[..., c] - b[..., c]).abs().max().item()
    with torch.no_grad(): a, b, c = p(q, img), p(q2, img), p(q3, img)
    ok(mx(a, b, arm) < 1e-5 and mx(a, b, grip) > 1e-3, f'{name}: 180個の触覚だけ変える → 腕の変化 {mx(a, b, arm):.1e}、グリッパー {mx(a, b, grip):.2f}')
    ok(mx(a, c, arm) > 1e-3, f'{name}: 特徴だけ変える → 腕は変わる {mx(a, c, arm):.2f}')
    x = q.clone().requires_grad_(); y = p(x, img); g = torch.autograd.grad(y[..., arm].pow(2).sum(), x, retain_graph=True)[0]; h = torch.autograd.grad(y[..., grip].pow(2).sum(), x)[0]
    ok(g[:, 36:216].abs().max() == 0 and g[:, 216:].abs().max() > 0 and h[:, 36:216].abs().max() > 0, f'{name}: 勾配 腕→180個 {g[:, 36:216].abs().max().item():.1e}、腕→特徴 {g[:, 216:].abs().max().item():.1e}、グリッパー→180個 {h[:, 36:216].abs().max().item():.1e}')
    p.train(); act = torch.randn(B, 50, 216, device=D); pad = torch.zeros(B, 50, dtype=torch.bool, device=D); L = p(q, img, act, pad)['loss']; L.backward()
    ok(torch.isfinite(L) and all(v.grad.abs().sum() > 0 for v in p.model.input_proj_residual.parameters()), f'{name}: 学習の損失が有限で、特徴のトークンに勾配が届く')
    S = demos[0][1]; f = F.episode(S); on = F.online(); o = np.stack([on(s) for s in S])
    ok(np.abs(f - o).max() < 1e-4, f'{name}: 学習時の一括計算と実機用の逐次計算が一致（最大差 {np.abs(f - o).max():.1e}）')
    ok(np.array_equal(F.episode(S[:120]), f[:120]), f'{name}: 過去の値だけを使う（後ろを切っても同じ）')
    ok(np.abs(F.episode(EP.apply(S)) - f).max() < 2e-3, f'{name}: 型を除いた後の入力でも同じ（最大差 {np.abs(F.episode(EP.apply(S)) - f).max():.1e}）')
    off = S.copy(); off[:, 36:] += np.random.default_rng(0).normal(0, 300, 180); ok(np.abs(F.episode(off) - f).max() < 2e-3, f'{name}: 一定の基準値のずれで変わらない')
    # データセット: ④と同じサンプル列
    norm = {k: v for k, v in np.load(C4.with_name('dataset_stats.npz')).items() if k != 'example_qpos'}; mk = lambda mode, r: utils.EpisodicDataset(DS, ['camera_right'], norm, mode, 50, rgb_aug=True, mask_aug=True, occlusion_aug=True, tactile_aug=parse_tactile_aug('p=0.8,gain=1:1,taxel_sd=0,offset_scale=1.5'), scene_shift=SceneShift(parse_scene_shift('default'), DS), empty_pattern=EP, residual_features=r)
    if name == 'pc4': d4 = mk('train', None)
    dn = mk('train', F); A._jitter.clear(); A._jitter.update(plain=utils.EpisodicDataset.policy_state, features=F)
    def draw(d, patched, seed=5):
        keep = utils.EpisodicDataset.policy_state
        if patched: utils.EpisodicDataset.policy_state = A.policy_state
        np.random.seed(seed); torch.manual_seed(seed); o = [d[i] for i in (3, 40, 77)]; utils.EpisodicDataset.policy_state = keep; return o
    u, v, w = draw(d4, False), draw(dn, True), draw(dn, False)
    ok(all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1][:216]) and torch.equal(a[2], b[2]) for a, b in zip(u, v)), f'{name}: 画像・216個の状態・教師が④のデータと一致（特徴を除く）')
    j, c = np.stack([b[1][216:].numpy() for b in v]).reshape(3, 2, n), np.stack([b[1][216:].numpy() for b in w]).reshape(3, 2, n)
    ok(np.allclose(j[..., -1], c[..., -1]) and (n == 1 or np.abs(j[..., :-1] - c[..., :-1]).max() > .05), f'{name}: 揺らしは主成分だけを変え、強さは変えない（主成分の変化 {np.abs(j[..., :-1] - c[..., :-1]).max() if n > 1 else 0:.2f}）')
    dv = mk('test', F); utils.EpisodicDataset.policy_state = A.policy_state; r = dv.policy_state(dv.joints[0, 100], 0, 100)[216:]; utils.EpisodicDataset.policy_state = A._jitter['plain']; ok(np.array_equal(r, dv.residual[0, 100]), f'{name}: 学習用以外は揺らさない')
    if n > 1:
        tr = np.concatenate(F.contacts['train']); rg = np.random.default_rng(0); k = rg.choice(np.flatnonzero(np.linalg.norm(tr[:, 0], axis=1) > 3000), 300); z = lambda r: F.encode(tr[k], None) if r is None else np.stack([F.encode(tr[i], r) for i in k]); lines.append(f'参考: 接触中の揺らしによる主成分の動き（標準化後の標準偏差）左 {(z(rg) - z(None))[:, :4].std(0).round(2)} 右 {(z(rg) - z(None))[:, 5:9].std(0).round(2)}')
    del p; torch.cuda.empty_cache()
lines.append('すべて合格' if all(res) else '不合格あり'); print(lines[-1]); (AT / 'out/test.txt').write_text('\n'.join(lines) + '\n'); sys.exit(not all(res))
