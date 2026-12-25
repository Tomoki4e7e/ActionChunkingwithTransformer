"""Unit test of src/modality_weight_act.py (⑫b) on ④'s checkpoint (④'s weights loaded, arm-branch modules random).
  python test_modality_weight.py"""
import sys
from pathlib import Path
import torch, yaml
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'src')]
from attention_eval import load_policy
import modality_weight_act as W
C4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
torch.manual_seed(0)
p4, cfg, _ = load_policy(C4, 'cuda', state_transform=True)
p = W.make_weight_policy(dict(cfg, device='cuda', pretrained_backbone=False, ckpt_dir=None))
missing, unexpected = p.load_state_dict(torch.load(C4, map_location='cpu', weights_only=True), strict=False)
p.cuda().eval(); net = p.model
ok = lambda c, msg: print(('PASS ' if c else 'FAIL ') + msg) or c
res = [ok(not unexpected and all(k.startswith('model.mw_') for k in missing), f'④ weights load; only the new modules are missing ({len(missing)} tensors)')]
with torch.no_grad():
    for prm in net.mw_arm_head.parameters(): prm.normal_(0, .05)          # random head, so the branches have non-trivial outputs
B = 3; q = torch.randn(B, 216, device='cuda'); img = torch.rand(B, 1, 3, 240, 320, device='cuda')
ARM, NON = W.ARM, [c for c in range(216) if c not in W.ARM]
with torch.no_grad():
    a = p(q, img); a4 = p4(q, img)
    res.append(ok(a.shape == (B, 50, 216), f'output shape {tuple(a.shape)}'))
    res.append(ok((a[..., NON] - a4[..., NON]).abs().max().item() < 1e-5, f'gripper / other channels identical to ④ (max diff {(a[..., NON] - a4[..., NON]).abs().max().item():.1e})'))
    w = net._mw['w']; res.append(ok(torch.allclose(w.sum(1), torch.ones_like(w.sum(1))) and w.shape == (B, 5, 2), 'weights (B, 5 branches, 2 arms) sum to 1'))
    base = net._mw['mu'].clone()
    def changed(q2, img2):
        p(q2, img2); return (net._mw['mu'] - base).abs().amax((0, 2, 3))     # per branch
    q_img = changed(q, torch.rand_like(img))
    q2 = q.clone(); q2[:, :18] += torch.randn(B, 18, device='cuda'); q_j = changed(q2, img)
    q2 = q.clone(); q2[:, 18:36] += torch.randn(B, 18, device='cuda'); q_t = changed(q2, img)
    q2 = q.clone(); q2[:, 126:216] += torch.randn(B, 90, device='cuda'); q_l = changed(q2, img)
    q2 = q.clone(); q2[:, 36:126] += torch.randn(B, 90, device='cuda'); q_r = changed(q2, img)
    E = torch.stack([q_img, q_j, q_t, q_l, q_r])                               # rows: changed modality, columns: branch
    off = E[~torch.eye(5, dtype=torch.bool, device='cuda')].max().item(); diag = E.diagonal().min().item()
    print('change of each branch (rows: changed input image/joints/torque/ltouch/rtouch, columns: branch)\n', E.cpu().numpy().round(5))
    res.append(ok(off < 1e-5 and diag > 1e-4, f'each branch sees only its modality (largest cross change {off:.1e}, smallest own change {diag:.1e})'))
    for prm in [x for n, x in net.named_parameters() if n.startswith('mw_')]: prm.add_(torch.randn_like(prm) * .1)
    b = p(q, img); res.append(ok((b[..., NON] - a[..., NON]).abs().max().item() < 1e-5, 'changing the arm-branch weights leaves the gripper / other channels unchanged'))
    res.append(ok((b[..., ARM] - a[..., ARM]).abs().max().item() > 1e-4, 'and does change the arm channels'))
p.train(); act = torch.randn(B, 50, 216, device='cuda'); pad = torch.zeros(B, 50, dtype=torch.bool, device='cuda'); pad[0, 40:] = True
loss = p(q, img, act, pad); loss['loss'].backward()
g_new = [x.grad for n, x in net.named_parameters() if n.startswith('mw_')]; g_old = [x.grad for n, x in net.named_parameters() if not n.startswith('mw_') and x.requires_grad]
res.append(ok(torch.isfinite(loss['loss']) and all(g is not None and torch.isfinite(g).all() for g in g_new), f'loss {loss["loss"].item():.3f} (NLL {loss["mw_nll"].item():.3f}); every new parameter gets a finite gradient'))
res.append(ok(all(g is None or torch.isfinite(g).all() for g in g_old), '④ parameters: gradients finite'))
print('ALL PASS' if all(res) else 'SOME FAILED'); sys.exit(0 if all(res) else 1)
