"""Unit test of src/modality_split_act.py (⑬) on ④'s checkpoint (weights only used as a realistic network).
  python test_modality_split.py"""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'src')]
from attention_eval import load_policy
import modality_split_act as M
C4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
torch.manual_seed(0)
p4, cfg, _ = load_policy(C4, 'cuda', state_transform=True)
p13, _, _ = load_policy(C4, 'cuda', state_transform=True); M.install(p13.model)
ok = lambda c, msg: print(('PASS ' if c else 'FAIL ') + msg) or c
res = []
res.append(ok(list(p4.state_dict()) == list(p13.state_dict()), 'state dict keys identical to ④ (no new parameters)'))
B = 3; q = torch.randn(B, 216, device='cuda'); img = torch.rand(B, 1, 3, 240, 320, device='cuda')
with torch.no_grad():
    a = p13(q, img); q2 = q.clone(); q2[:, 36:216] = torch.randn(B, 180, device='cuda') * 3; b = p13(q2, img)
    arm = [*range(7), *range(9, 16)]; grip = [7, 8, 16, 17]
    res.append(ok(a.shape == (B, 50, 216), f'output shape {tuple(a.shape)}'))
    res.append(ok((a[..., arm] - b[..., arm]).abs().max().item() < 1e-5, f'arm channels ignore the touch (max change {(a[..., arm] - b[..., arm]).abs().max().item():.2e})'))
    res.append(ok((a[..., grip] - b[..., grip]).abs().max().item() > 1e-3, f'gripper channels see the touch (max change {(a[..., grip] - b[..., grip]).abs().max().item():.2e})'))
    c4a, c4b = p4(q, img), p4(q2, img)
    res.append(ok((c4a[..., arm] - c4b[..., arm]).abs().max().item() > 1e-3, f'④ arm channels do see the touch (control, max change {(c4a[..., arm] - c4b[..., arm]).abs().max().item():.2e})'))
    q3 = q.clone(); q3[:, :36] += torch.randn(B, 36, device='cuda'); d = p13(q3, img)
    res.append(ok((a[..., arm] - d[..., arm]).abs().max().item() > 1e-3, 'arm channels still see angles / torque'))
    lat = torch.randn(B, 32, device='cuda')
    e1 = p13.model(q, p13.image_input(img), None, latent_sample=lat)[0]; e2 = p13.model(q2, p13.image_input(img), None, latent_sample=lat)[0]
    res.append(ok((e1[..., arm] - e2[..., arm]).abs().max().item() < 1e-5, 'also with a non-zero latent sample'))
p13.train(); act = torch.randn(B, 50, 216, device='cuda'); pad = torch.zeros(B, 50, dtype=torch.bool, device='cuda'); pad[0, 40:] = True
loss = p13(q, img, act, pad); loss['loss'].backward()
g = [x.grad for x in p13.parameters() if x.requires_grad]
res.append(ok(all(x is None or torch.isfinite(x).all() for x in g) and torch.isfinite(loss['loss']), f'training loss {loss["loss"].item():.3f} and gradients finite'))
res.append(ok(p13.model.input_proj_tactile.weight.grad.abs().sum() > 0, 'touch projection still gets gradient (through the gripper / other channels)'))
print('ALL PASS' if all(res) else 'SOME FAILED'); sys.exit(0 if all(res) else 1)
