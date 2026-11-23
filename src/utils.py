import numpy as np
import torch
import os
from torch.utils.data import DataLoader

import IPython
e = IPython.embed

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
    def __init__(self, dataset_dir, camera_names, norm_stats, mode, action_horizon=None):
        self.norm_stats = norm_stats
        self.mode = mode
        self.is_sim = False
        split_dir = os.path.join(dataset_dir, mode)
        self.joints = np.load(os.path.join(split_dir, 'robot_states.npy'), mmap_mode='r')
        self.lengths = episode_lengths(split_dir, self.joints)
        self.action_horizon = self.joints.shape[1] if action_horizon is None else action_horizon
        if self.action_horizon < 1:
            raise ValueError('action_horizon must be positive')
        self.images = {}
        for cam in camera_names:
            images = np.load(os.path.join(split_dir, f'{cam}.npy'), mmap_mode='r')
            if images.shape[:2] != self.joints.shape[:2]:
                raise ValueError(f'{split_dir}: {cam} and robot_states must share episode and time axes')
            self.images[cam] = images

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        length = self.lengths[index]
        start = np.random.randint(length - 1)  # Every observation has a real next action.
        joints = self.joints[index, :length]
        qpos = (joints[start] - self.norm_stats['qpos_mean']) / self.norm_stats['qpos_std']
        actions = joints[start + 1:start + 1 + self.action_horizon]
        padded = np.zeros((self.action_horizon, joints.shape[1]), dtype=np.float32)
        padded[:len(actions)] = (actions - self.norm_stats['action_mean']) / self.norm_stats['action_std']
        is_pad = np.arange(self.action_horizon) >= len(actions)

        images = np.stack([frames[index, start] for frames in self.images.values()])
        image_data = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        return image_data, torch.from_numpy(qpos).float(), torch.from_numpy(padded), torch.from_numpy(is_pad)


def get_norm_stats(dataset_dir):
    real_frames = []
    for mode in ('train', 'test'):
        split_dir = os.path.join(dataset_dir, mode)
        states = np.load(os.path.join(split_dir, 'robot_states.npy'))
        lengths = episode_lengths(split_dir, states)
        real_frames.extend(torch.from_numpy(episode[:length]) for episode, length in zip(states, lengths))
    frames = torch.cat(real_frames)
    mean = frames.mean(dim=0).numpy()
    std = frames.std(dim=0).clamp_min(1e-2).numpy()
    return {'action_mean': mean, 'action_std': std, 'qpos_mean': mean, 'qpos_std': std,
            'example_qpos': states}


def load_data(dataset_dir, camera_names, batch_size_train, batch_size_val, action_horizon=None):
    print(f'\nData from: {dataset_dir}\n')
    norm_stats = get_norm_stats(dataset_dir)
    train_dataset = EpisodicDataset(dataset_dir, camera_names, norm_stats, 'train', action_horizon)
    val_dataset = EpisodicDataset(dataset_dir, camera_names, norm_stats, 'test', action_horizon)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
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
