"""Which outputs does the joint/torque token dropout (proprio_dropout) reach in ④ / ⑭ / ⑬ / ⑫b? CPU, train mode, fixed seed.
Two forwards with the same torch seed (same dropout masks): qpos as is, and qpos with only the 36 joint + torque channels perturbed.
A sample whose output channel does not change got no joint/torque information on that channel in this forward (the token was dropped).
Expected with p = 0.3 for a channel fed only through ④'s proprio token: ~30 % unchanged. -> out/dropout_paths.txt"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_act
torch.set_num_threads(3)
SP = '/tmp/claude-1000/-home-airec-catkin-ws-src-inoue/a575a9e5-60d5-5723-85e8-376d8b71cab4/scratchpad'
L = ROOT / 'log/sock_v4'
M = {'④': L / 'off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt',
     '⑭ (dry run ckpt)': sorted(Path(SP).glob('m14b_dry/*/policy_last.ckpt'))[-1],
     '⑬': L / 'off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt',
     '⑫b (④ weights + random arm branches; no ⑫b ckpt yet)': None}
ARM, GRIP = [*range(7), *range(9, 16)], [7, 8, 16, 17]
B = 200; g = torch.Generator().manual_seed(0)
q = torch.randn(B, 216, generator=g); q2 = q.clone(); q2[:, :36] += torch.randn(B, 36, generator=g)
q3 = q.clone(); q3[:, 36:] += torch.randn(B, 180, generator=g)
img = torch.rand(B, 1, 3, 96, 128, generator=g)
lines = []
for name, ck in M.items():
    if ck is None:      # ⑫b: build from its config, load ④'s weights into the shared part, random (non-zero) arm head
        import yaml, modality_weight_act as W
        cfg = yaml.safe_load(next(L.glob('off_nogeom_noattn_armweight/*/config.yaml')).read_text())
        model = W.make_weight_policy(dict(cfg, device='cpu', pretrained_backbone=False, ckpt_dir=None))
        print(model.load_state_dict(torch.load(M['④'], map_location='cpu', weights_only=True), strict=False).missing_keys[:3])
        torch.nn.init.normal_(model.model.mw_arm_head.weight, std=.02)
    else:
        model, config, _ = eval_act.load_policy(ck, 'cpu', state_transform=True)
    net = model
    while not hasattr(net, 'transformer'): net = net.model
    net.train()
    def run(x):
        torch.manual_seed(123); out = []
        with torch.no_grad():
            for a in range(0, B, 50): out.append(net(x[a:a + 50], img[a:a + 50], None)[0])
        return torch.cat(out)
    base, pj, pt = run(q), run(q2), run(q3)
    ch = lambda o, c: ((o[..., c] - base[..., c]).abs().amax((1, 2)) > 1e-6).float()
    lines.append(f'{name}: proprio_dropout={net.proprio_dropout}, tactile_dropout={net.tactile_dropout}; samples whose output is UNCHANGED by '
                 f'a joint/torque change: arm {1 - ch(pj, ARM).mean():.2f}, gripper {1 - ch(pj, GRIP).mean():.2f}; by a touch change: arm {1 - ch(pt, ARM).mean():.2f}, gripper {1 - ch(pt, GRIP).mean():.2f}')
    print(lines[-1], flush=True)
    del model, net
(HERE / 'out/dropout_paths.txt').write_text('\n'.join(lines) + '\n')
