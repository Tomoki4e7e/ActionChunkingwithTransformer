"""⑭ data path with ALL of ④'s training augmentations on (rgb + shadow + geometry, mask, occlusion, tactile p=0.8 offset 1.5, scene shift default,
empty pattern), built exactly as imitate_episodes.py builds them: patched vs unpatched dataset, same numpy + torch seeds -> every returned
item identical except the gripper targets (channels 7, 8, 16, 17). -> out/intent_fullaug_check.txt"""
import random, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src')]
import utils, intent_target_act as I
from rgb_augment import RGBAugmentConfig, parse_geometry
from tactile_augment import parse_tactile_aug
from scene_shift import SceneShift, parse_scene_shift
from tactile_empty_pattern import EmptyPattern
DATA = str(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
pat = EmptyPattern(ROOT / 'log/tactile_empty_pattern/both.npz'); stats = utils.get_norm_stats(DATA, pat)
rgb = parse_geometry('shift_x=4.9,shift_up=3.3,shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5', RGBAugmentConfig(p_shadow=0.3))
kw = dict(norm_stats=stats, mode='train', action_horizon=50, rgb_aug=rgb, mask_aug=True, occlusion_aug=True,
          tactile_aug=parse_tactile_aug('p=0.8,gain=1:1,taxel_sd=0,offset_scale=1.5'),
          scene_shift=SceneShift(parse_scene_shift('default'), DATA), empty_pattern=pat)
def seed(s): np.random.seed(s); torch.manual_seed(s); random.seed(s)
plain = utils.EpisodicDataset(DATA, ['camera_right'], **kw); A = []
idx = list(range(0, 100, 9))
for i in idx: seed(500 + i); A.append(plain[i])
I.patch_dataset(); patched = utils.EpisodicDataset(DATA, ['camera_right'], **kw)
ch = [7, 8, 16, 17]; other = [c for c in range(216) if c not in ch]; ok, diff_grip, shifted = True, 0, 0
for a, i in zip(A, idx):
    seed(500 + i); b = patched[i]
    assert len(a) == len(b)
    for j, (x, y) in enumerate(zip(a, b)):
        x, y = np.asarray(x), np.asarray(y)
        if j == 2: ok &= np.array_equal(x[:, other], y[:, other]); diff_grip += int(not np.array_equal(x[:, ch], y[:, ch]))
        else: ok &= np.array_equal(x, y)
txt = (f'{len(idx)} samples, all of ④\'s augmentations on: every item identical except the gripper targets: {ok}; '
       f'samples whose gripper targets changed: {diff_grip}; items per sample: {len(A[0])}')
print(txt); (HERE / 'out/intent_fullaug_check.txt').write_text(txt + '\n'); assert ok
