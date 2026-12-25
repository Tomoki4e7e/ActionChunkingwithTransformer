"""Offline evaluation of ⑬ / ⑫b (modality_weight_act.py, marker modality_weight.json) / ⑫ (src/modality_split_act.py): the modes of analysis/next_contact/eval_goal_act.py (rollout = torque-
corrected closed loop, configs plain and return; demos; reach; regrasp) with a loader that installs the modality split when
modality_split.json lies beside the checkpoint. Any other checkpoint loads as before.
  python eval_act.py <rollout|demos|reach|regrasp> <ckpt> <name>"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'analysis/next_contact'), str(ROOT / 'src')]
import eval_goal_act as G
inner = G.E.load_policy


def load_weight_policy(ckpt, device):
    """⑫b checkpoint: build with the arm-branch modules, then load (strict)."""
    import numpy as np, torch, yaml, modality_weight_act as W
    config = yaml.safe_load(Path(ckpt).with_name('config.yaml').read_text())
    model = W.make_weight_policy(dict(config, device=device, pretrained_backbone=False, ckpt_dir=None))
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True)); model.to(device).eval()
    with np.load(Path(ckpt).with_name('dataset_stats.npz')) as s:
        norm = {k: torch.as_tensor(s[k], dtype=torch.float32, device=device) for k in ('qpos_mean', 'qpos_std')}
    print('⑫b arm modality weighting loaded')
    return model, config, norm


def load_policy(ckpt, device, state_transform=False):
    if (Path(ckpt).parent / 'modality_weight.json').is_file():
        return load_weight_policy(ckpt, device)
    model, config, norm = inner(ckpt, device, state_transform)
    marker = Path(ckpt).parent / 'modality_split.json'
    if marker.is_file():
        import modality_split_act as M
        M.install(model.model, json.loads(marker.read_text())['split']); print('modality split installed:', marker.read_text())
    return model, config, norm


G.E.load_policy = load_policy
if __name__ == '__main__':
    import resource, torch
    torch.set_num_threads(3); mode, ck, name = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
    if mode == 'regrasp':
        import diagnose as D; D.regrasp(D.policy(str(ck)), name)
    else:
        {'rollout': G.rollout, 'demos': G.E.demos, 'reach': G.E.reach}[mode](G.E.Policy(ck), name)
    print(mode, name, 'peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
