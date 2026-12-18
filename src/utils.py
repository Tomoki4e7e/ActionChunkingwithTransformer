import numpy as np
import torch
import os
from torch.utils.data import DataLoader

try:
    from geometry_target import geometry_target as garment_geometry
    from mask_augment import MaskAugmentConfig, OcclusionAugmentConfig, augment_regions, occlude, protected_region, unpack
    from rgb_augment import RGBAugmentConfig, augment_rgb
    from tactile_augment import TactileAugmentConfig, augment_tactile, episode_baselines
    from scene_shift import SceneShift
except ImportError:  # Imported as src.utils (tests).
    from .geometry_target import geometry_target as garment_geometry
    from .mask_augment import MaskAugmentConfig, OcclusionAugmentConfig, augment_regions, occlude, protected_region, unpack
    from .rgb_augment import RGBAugmentConfig, augment_rgb
    from .tactile_augment import TactileAugmentConfig, augment_tactile, episode_baselines
    from .scene_shift import SceneShift

# Region masks for mask-guided augmentation: region name -> file suffix next to <camera>.npy.
REGION_FILES = {'garment': 'sock', 'body': 'foot', 'robot': 'robot', 'gripper': 'gripper'}

import IPython
e = IPython.embed

def augment_background_luma(image, packed_mask, strong=False):
    """Randomize only eligible background pixels in a [sock, foot, luma] image."""
    probability, noise_std, blend = (0.9, 0.10, (0.85, 1.0)) if strong else (0.5, 0.04, (0.3, 0.7))
    if torch.rand(()).item() >= probability:
        return
    luma = image[2]
    eligible = torch.from_numpy(np.unpackbits(packed_mask, axis=-1, count=luma.shape[-1])).bool()
    texture = torch.nn.functional.interpolate(
        torch.rand(1, 1, 6, 8), size=luma.shape, mode='bicubic', align_corners=False
    )[0, 0]
    texture = (texture + noise_std * torch.randn_like(luma)).clamp_(0, 1)
    alpha = torch.empty(()).uniform_(*blend)
    luma.copy_(torch.where(eligible, torch.lerp(luma, texture, alpha), luma))

def episode_lengths(split_dir, states):
    """episode_end.npy stores cumulative counts of real frames, excluding padding."""
    if states.ndim != 3 or not states.shape[0]:
        raise ValueError(f'{split_dir}: expected state data shaped (episodes, steps, channels)')
    count, width = states.shape[:2]
    path = os.path.join(split_dir, 'episode_end.npy')
    if os.path.isfile(path):
        ends = np.load(path)
        if ends.shape != (count,) or not np.issubdtype(ends.dtype, np.integer):
            raise ValueError(f'{path}: expected one integer endpoint per episode')
        lengths = np.diff(ends.astype(np.int64), prepend=0)
    else:
        # Older, fixed-length splits may not include episode_end.npy.
        lengths = np.full(count, width, dtype=np.int64)
    if np.any(lengths < 2) or np.any(lengths > width):
        raise ValueError(f'{split_dir}: episode lengths must be between 2 and {width}')
    return lengths


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dir, camera_names, norm_stats, mode, action_horizon=None,
                 strong_background_aug=False, rgb_aug=False, mask_aug=False, occlusion_aug=False,
                 attention_target=False, geometry_target=False, tactile_aug=False, scene_shift=False,
                 residual_features=None, empty_pattern=None):
        self.norm_stats = norm_stats
        # Right empty-close pattern removal (tactile_empty_pattern.py): applied to every state row (observation and
        # action chunk) before the tactile augmentation, in every split; the normalization statistics include it.
        self.empty_pattern = empty_pattern
        self.mode = mode
        self.strong_background_aug = strong_background_aug
        # Mask-free RGB augmentation; training split only.
        self.rgb_aug = RGBAugmentConfig() if rgb_aug is True else (rgb_aug or None)
        self.mask_aug = MaskAugmentConfig() if mask_aug is True else (mask_aug or None)
        self.occlusion_aug = OcclusionAugmentConfig() if occlusion_aug is True else (occlusion_aug or None)
        # D-2: also return the protected region (gripper + garment-body contact) at 1/8 resolution,
        # warped like the image, as the target of the attention-guidance loss. Training split only.
        self.attention_target = bool(attention_target) and mode == 'train'
        # Auxiliary geometry loss: garment geometry (geometry_target.py) from the sock, foot and gripper
        # masks after the same warp as the image. Training split only.
        self.geometry_target = bool(geometry_target) and mode == 'train'
        # Tactile contact-strength augmentation (tactile_augment.py); 216-channel state only.
        self.tactile_aug = TactileAugmentConfig() if tactile_aug is True else (tactile_aug or None)
        # Scene shift (scene_shift.py): move person + garment, relabel the arm targets. A SceneShift instance.
        self.scene_shift = scene_shift or None
        if mode != 'train':
            self.rgb_aug = self.mask_aug = self.occlusion_aug = self.tactile_aug = self.scene_shift = None
        self.region_masks = {}
        self.is_sim = False
        split_dir = os.path.join(dataset_dir, mode)
        self.joints = np.load(os.path.join(split_dir, 'robot_states.npy'), mmap_mode='r')
        self.lengths = episode_lengths(split_dir, self.joints)
        self.action_horizon = self.joints.shape[1] if action_horizon is None else action_horizon
        if self.action_horizon < 1:
            raise ValueError('action_horizon must be positive')
        # Residual tactile tokens (residual_tactile.py), computed once from the measured tactile, so --tactile_aug
        # does not change them: (episodes, T, 2 * feature_dim), appended to the normalized state.
        self.residual = None
        if residual_features is not None:
            names = [line.split(',')[1] for line in open(os.path.join(split_dir, 'episodes.csv')).read().split()[1:]]
            features = residual_features.split(dataset_dir, mode)
            self.residual = np.zeros((*self.joints.shape[:2], 2 * residual_features.feature_dim), dtype=np.float32)
            for i, (name, length) in enumerate(zip(names, self.lengths, strict=True)):
                if len(features[name]) != length:
                    raise ValueError(f'{split_dir}: {name} has {length} steps but {len(features[name])} feature rows')
                self.residual[i, :length] = features[name]
        if self.tactile_aug is not None:
            if self.joints.shape[-1] != 216:
                raise ValueError('--tactile_aug needs the 216-channel state (18 angle + 18 torque + 180 tactile)')
            self.tactile_baselines = episode_baselines(self.joints, self.lengths)
            if self.empty_pattern is not None:
                self.tactile_baselines = self.empty_pattern.apply(self.tactile_baselines)
            self.tactile_offset_sd = self.tactile_baselines.std(axis=0)  # spread of baselines over train episodes
        self.images = {}
        self.background_masks = {}
        for cam in camera_names:
            images = np.load(os.path.join(split_dir, f'{cam}.npy'), mmap_mode='r')
            if images.shape[:2] != self.joints.shape[:2]:
                raise ValueError(f'{split_dir}: {cam} and robot_states must share episode and time axes')
            self.images[cam] = images
            mask_path = os.path.join(split_dir, f'{cam}_background.packbits.npy')
            if mode == 'train' and os.path.isfile(mask_path):
                masks = np.load(mask_path, mmap_mode='r')
                if (images.ndim != 5 or images.shape[-1] != 3 or masks.dtype != np.uint8
                        or masks.shape != (*images.shape[:3], (images.shape[3] + 7) // 8)):
                    raise ValueError(f'{mask_path}: expected a packed background mask aligned with images')
                self.background_masks[cam] = masks
            if (self.mask_aug is not None or self.occlusion_aug is not None or self.attention_target or self.geometry_target
                    or self.scene_shift is not None):
                regions = {}
                for region, suffix in REGION_FILES.items():
                    path = os.path.join(split_dir, f'{cam}_{suffix}.packbits.npy')
                    if os.path.isfile(path):
                        masks = np.load(path, mmap_mode='r')
                        if masks.shape != (*images.shape[:3], (images.shape[3] + 7) // 8):
                            raise ValueError(f'{path}: expected packed masks aligned with {cam}.npy')
                        regions[region] = masks
                if not {'garment', 'body'} <= set(regions):
                    raise ValueError(f'--mask_aug/--occlusion_aug need {cam}_sock.packbits.npy and '
                                     f'{cam}_foot.packbits.npy in {split_dir}')
                if (self.occlusion_aug is not None or self.attention_target or self.geometry_target) and 'gripper' not in regions:
                    raise ValueError(f'--occlusion_aug/--attn_guide_weight/--geom_aux_weight need {cam}_gripper.packbits.npy in {split_dir} '
                                     '(generate_robot_masks.py, then prepare_sock_v4_rgb.py --add-masks robot gripper)')
                if self.scene_shift is not None and not {'robot', 'gripper'} <= set(regions):
                    raise ValueError(f'--scene_shift needs {cam}_robot.packbits.npy and {cam}_gripper.packbits.npy in {split_dir}')
                self.region_masks[cam] = regions
        if mode == 'train' and strong_background_aug and not self.background_masks:
            raise ValueError('--strong_background_aug requires a training dataset with packed background masks')

    def __len__(self):
        return len(self.lengths)

    def policy_state(self, observed, index, step):
        """Normalized state(s) and, with residual tokens, the features of the same episode(s) and step(s)."""
        qpos = (observed - self.norm_stats['qpos_mean']) / self.norm_stats['qpos_std']
        return qpos if self.residual is None else np.concatenate([qpos, self.residual[index, step]], axis=-1)

    def __getitem__(self, index):
        length = self.lengths[index]
        start = np.random.randint(length - 1)  # Every observation has a real next action.
        joints = self.joints[index, :length]
        observed = joints[start]
        actions = joints[start + 1:start + 1 + self.action_horizon]
        if self.empty_pattern is not None:
            rows = self.empty_pattern.apply(np.concatenate([observed[None], actions]))
            observed, actions = rows[0], rows[1:]
        if self.tactile_aug is not None:
            # One draw for the observation and the whole chunk: arm targets unchanged, tactile targets consistent.
            rows = augment_tactile(np.concatenate([observed[None], actions]), self.tactile_baselines[index],
                                   self.tactile_offset_sd, self.tactile_aug)
            observed, actions = rows[0], rows[1:]
        shift = self.scene_shift.plan(joints, start) if self.scene_shift is not None else None
        if shift is not None:
            observed, actions = self.scene_shift.relabel(observed, actions, *shift)
        qpos = self.policy_state(observed, index, start)
        padded = np.zeros((self.action_horizon, joints.shape[1]), dtype=np.float32)
        padded[:len(actions)] = (actions - self.norm_stats['action_mean']) / self.norm_stats['action_std']
        is_pad = np.arange(self.action_horizon) >= len(actions)

        images = np.stack([frames[index, start] for frames in self.images.values()])
        all_masks = {}
        for camera_index, cam in enumerate(self.images):
            if cam in self.region_masks:
                width = images.shape[2]
                all_masks[cam] = {region: unpack(packed[index, start], width)
                                  for region, packed in self.region_masks[cam].items()}
                if shift is not None:
                    edited, moved = self.scene_shift.edit(
                        images[camera_index], {k: v.numpy() for k, v in all_masks[cam].items()}, shift[0], shift[1])
                    images[camera_index] = edited
                    all_masks[cam] = {k: torch.from_numpy(v) for k, v in moved.items()}
        image_data = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        targets, geometry, geometry_valid = [], [], []
        for camera_index, cam in enumerate(self.images):
            masks = None
            if cam in self.background_masks:
                augment_background_luma(image_data[camera_index], self.background_masks[cam][index, start],
                                        strong=self.strong_background_aug)
            if cam in self.region_masks:
                masks = all_masks[cam]
                if self.mask_aug is not None:
                    image_data[camera_index] = augment_regions(image_data[camera_index], masks, self.mask_aug)
                if self.occlusion_aug is not None:
                    image_data[camera_index] = occlude(image_data[camera_index], masks, self.occlusion_aug)
            # Mask channels that must follow the image warp: [attention target][sock, foot, gripper].
            extra = []
            if self.attention_target:
                extra.append(protected_region(masks, self.occlusion_aug or OcclusionAugmentConfig()).float())
            if self.geometry_target:
                extra += [masks[region].float() for region in ('garment', 'body', 'gripper')]
            extra = torch.stack(extra) if extra else None
            if self.rgb_aug is not None:
                if extra is None:
                    image_data[camera_index] = augment_rgb(image_data[camera_index], self.rgb_aug)
                else:
                    image_data[camera_index], extra = augment_rgb(image_data[camera_index], self.rgb_aug, extra)
            if self.attention_target:
                targets.append(torch.nn.functional.avg_pool2d(extra[:1], 8)[0])  # (H/8, W/8) coverage in [0, 1]
            if self.geometry_target:
                value, valid = garment_geometry(*(extra[-3:] > 0.5))
                geometry.append(value)
                geometry_valid.append(valid)
        sample = (image_data, torch.from_numpy(qpos).float(), torch.from_numpy(padded), torch.from_numpy(is_pad))
        extras = {}
        if self.attention_target:
            extras['attn_target'] = torch.stack(targets)  # (cameras, H/8, W/8)
        if self.geometry_target:
            extras['geom_target'] = torch.stack(geometry)  # (cameras, GEOM_DIM)
            extras['geom_valid'] = torch.stack(geometry_valid)
        if extras:
            sample += (extras,)
        return sample


def get_norm_stats(dataset_dir, empty_pattern=None):
    real_frames = []
    for mode in ('train', 'test'):
        split_dir = os.path.join(dataset_dir, mode)
        states = np.load(os.path.join(split_dir, 'robot_states.npy'))
        lengths = episode_lengths(split_dir, states)
        if empty_pattern is not None:
            states = empty_pattern.apply(states)
        real_frames.extend(torch.from_numpy(episode[:length]) for episode, length in zip(states, lengths))
    frames = torch.cat(real_frames)
    mean = frames.mean(dim=0).numpy()
    std = frames.std(dim=0).clamp_min(1e-2).numpy()
    return {'action_mean': mean, 'action_std': std, 'qpos_mean': mean, 'qpos_std': std,
            'example_qpos': states}


def load_data(dataset_dir, camera_names, batch_size_train, batch_size_val, action_horizon=None,
              strong_background_aug=False, rgb_aug=False, mask_aug=False, num_workers=4, occlusion_aug=False,
              attention_target=False, geometry_target=False, tactile_aug=False, scene_shift=False,
              residual_features=None, empty_pattern=None):
    print(f'\nData from: {dataset_dir}\n')
    norm_stats = get_norm_stats(dataset_dir, empty_pattern)
    train_dataset = EpisodicDataset(dataset_dir, camera_names, norm_stats, 'train', action_horizon,
                                    strong_background_aug=strong_background_aug, rgb_aug=rgb_aug,
                                    mask_aug=mask_aug, occlusion_aug=occlusion_aug,
                                    attention_target=attention_target, geometry_target=geometry_target,
                                    tactile_aug=tactile_aug, scene_shift=scene_shift,
                                    residual_features=residual_features, empty_pattern=empty_pattern)
    val_dataset = EpisodicDataset(dataset_dir, camera_names, norm_stats, 'test', action_horizon,
                                  residual_features=residual_features, empty_pattern=empty_pattern)
    # Several persistent workers: CPU-side augmentation (~10 ms/sample) and short epochs (one sample per episode).
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True,
                                  num_workers=num_workers, prefetch_factor=2 if num_workers else None,
                                  persistent_workers=num_workers > 0)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


### env utils

def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])

def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose

### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result

def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
