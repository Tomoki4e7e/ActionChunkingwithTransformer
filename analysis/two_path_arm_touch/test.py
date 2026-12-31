"""src/two_path_act.py の試験 -> out/test.txt"""
import os, sys; sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '3'
from pathlib import Path
import numpy as np, torch, yaml
torch.set_num_threads(3); TP = Path(__file__).resolve().parent; ROOT = TP.parents[1]; os.chdir(ROOT); sys.path[:0] = [str(ROOT / 'src')]
import two_path_act as W; from attention_eval import load_policy
C4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'; D = 'cuda'; lines, res = [], []
def ok(c, m): c = bool(c); res.append(c); lines.append(('合格 ' if c else '不合格 ') + m); print(lines[-1], flush=True)
p4, cfg, _ = load_policy(C4, D, state_transform=True); w4 = torch.load(C4, map_location='cpu', weights_only=True)
mk = lambda h: W.TwoPathPolicy(dict(cfg, residual_tactile_dim=1, device=D, pretrained_backbone=False), h)
torch.manual_seed(0); p = mk(.5); miss, un = p.load_state_dict(w4, strict=False); p.to(D).eval(); arm = W.ARM; rest = [i for i in range(216) if i not in arm]; grip = [7, 16]
ok(not un and all('residual' in k for k in miss) and len(miss) == 5, '④の重みに足されたのは強さのトークンだけ')
z = np.load(C4.with_name('dataset_stats.npz')); S = np.load(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/test/robot_states.npy', mmap_mode='r'); I = np.load(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/test/camera_right.npy', mmap_mode='r')
from tactile_empty_pattern import EmptyPattern; EP = EmptyPattern(C4.with_name('tactile_empty_pattern.npz')); ii = [(e, t) for e in range(4) for t in (20, 90, 150, 200)]
q0 = torch.tensor((EP.apply(np.stack([S[e, t] for e, t in ii]).astype(np.float64)) - z['qpos_mean']) / z['qpos_std'], dtype=torch.float32, device=D); B = len(ii); q = torch.cat([q0, torch.randn(B, 2, device=D)], 1); img = torch.tensor(np.stack([I[e, t] for e, t in ii]), device=D).permute(0, 3, 1, 2).float().div(255)[:, None]
mx = lambda a, b, c: (a[..., c] - b[..., c]).abs().max().item(); q2 = q.clone(); q2[:, 36:216] = 3 * torch.randn(B, 180, device=D); q3 = q.clone(); q3[:, 216:] += 1
with torch.no_grad():
    a4 = p4(q0, img); a, b, c = p(q, img), p(q2, img), p(q3, img); g4 = p.model._grip_pass_arm; a_ = p(q, img); g1 = p.model._grip_pass_arm
    ok(mx(a, a4, rest) < 1e-4 and (g1 - a4[..., arm]).abs().max() < 1e-4, f'④の重みで、グリッパー側の計算は④の全出力と一致（最大差 {mx(a, a4, rest):.1e}, 腕 {(g1 - a4[..., arm]).abs().max().item():.1e}）')
    ok(mx(a, b, arm) == 0 and mx(a, b, grip) > 1e-2, f'180個の触覚だけ変える → 腕 {mx(a, b, arm):.1e}、グリッパー {mx(a, b, grip):.2f}')
    ok(mx(a, c, arm) > 1e-3 and mx(a, c, rest) == 0, f'強さだけ変える → 腕 {mx(a, c, arm):.2f}、グリッパー側 {mx(a, c, rest):.1e}')
    ok(torch.equal(a, a_), '評価時は同じ入力で同じ出力（トルク隠しは無効）')
    ph = mk(.99); ph.load_state_dict(p.state_dict()); ph.to(D).eval(); ok(torch.equal(ph(q, img), a), '評価時の出力は隠す確率によらない')
x = q.clone().requires_grad_(); y = p(x, img); g = torch.autograd.grad(y[..., arm].pow(2).sum(), x, retain_graph=True)[0]; h = torch.autograd.grad(y[..., grip].pow(2).sum(), x)[0]
ok(g[:, 36:216].abs().max() == 0 and g[:, 216:].abs().max() > 0 and h[:, 36:216].abs().max() > 0 and h[:, 216:].abs().max() == 0, '勾配: 腕→180個 0、腕→強さ あり、グリッパー→180個 あり、グリッパー→強さ 0')
# 学習モードでの隠し方: ドロップアウトなしで、隠した手のトルクを0にした入力の腕の出力と一致し、グリッパー側は変わらない
for m in p.modules():
    if isinstance(m, torch.nn.Dropout): m.p = 0.
    if isinstance(m, torch.nn.MultiheadAttention): m.dropout = 0.
p.train(); p.model.proprio_dropout = 0.
with torch.no_grad():
    t = p(q, img); hd = p.model._two_path['hide']; qh = q.clone(); qh[:, 18:27] *= ~hd[:, :1]; qh[:, 27:36] *= ~hd[:, 1:]; p.eval(); e = p(qh, img); f = p(q, img); ok(mx(t, e, arm) < 1e-4 and mx(t, f, rest) < 1e-4 and mx(t, f, arm) > 1e-3 and 0 < hd.float().mean() < 1, f'学習時だけ、選ばれた手のトルクが腕の側で0になる（一致の差 {mx(t, e, arm):.1e}、グリッパー側の変化 {mx(t, f, rest):.1e}）')
    p.train(); n = torch.stack([(p(q, img), p.model._two_path['hide'])[1].float() for _ in range(40)]).mean((0, 1)); ok((n - .5).abs().max() < .08, f'隠す割合 左 {n[0]:.2f} 右 {n[1]:.2f}')
p.model.proprio_dropout = 1 - 1e-9
with torch.no_grad(): t = p(q, img); q5 = q.clone(); q5[:, 18:36] = 0; u = p(q5, img); ok(mx(t, u, arm) < 1e-5, '関節・トルクのトークンごと落ちたときは、隠しても何も足さない')
p.model.proprio_dropout = .3; act = torch.randn(B, 50, 216, device=D); pad = torch.zeros(B, 50, dtype=torch.bool, device=D); torch.manual_seed(1); L = p(q, img, act, pad); L['loss'].backward()
ok(torch.isfinite(L['loss']) and abs(L['loss'].item() - (L['l1'] + 10 * L['kl'] + L['l1_grip_pass_arm']).item()) < 1e-4 and p.model.input_proj_residual[0].weight.grad.abs().sum() > 0, '損失 = 今までの損失 + グリッパー側の腕の損失。勾配が届く')
N = np.load(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/train/robot_states.npy', mmap_mode='r'); X = ((np.concatenate([N[i, 5:200:5, 18:36] for i in range(100)]) - z['qpos_mean'][18:36]) / z['qpos_std'][18:36]); lines.append('参考: 隠す値(0)と実際のトルク9個の距離（標準化後の1個あたり）左 5%% %.2f 中央 %.2f / 右 5%% %.2f 中央 %.2f' % tuple(v for k in (slice(0, 9), slice(9, 18)) for v in np.percentile(np.sqrt((X[:, k] ** 2).mean(1)), [5, 50]))); print(lines[-1])
lines.append('すべて合格' if all(res) else '不合格あり'); print(lines[-1]); (TP / 'out/test.txt').write_text('\n'.join(lines) + '\n'); sys.exit(not all(res))
