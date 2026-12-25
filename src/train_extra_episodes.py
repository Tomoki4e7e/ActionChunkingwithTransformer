"""imitate_episodes.py with extra demonstrations from other splits added to the TRAINING set, without copying any data.
Same arguments. EXTRA_EPISODES = path of a JSON file and a group name, e.g. analysis/regrasp_folds/folds.json:A
(the group is a list of [split, episode name]).
  * the training dataset gets these episodes appended (memory-mapped from their split, images, masks and states alike);
  * the tactile-augmentation baselines and their spread are recomputed over the enlarged training set (training data only);
  * the normalization statistics are NOT changed: utils.get_norm_stats still reads the original train + test splits, as for
    every earlier run, so the statistics are identical to those of the run without the extra episodes;
  * the validation set (test split, used only for the loss curves and policy_best) is not changed.
Nothing else of the training changes; the checkpoint is the plain ACT of imitate_episodes.py."""
import csv, json, os

import numpy as np

import imitate_episodes
import utils
from tactile_augment import episode_baselines

GROUP = os.environ['EXTRA_EPISODES']
plain_init = utils.EpisodicDataset.__init__


class Concat:
    """Episodes of several memory-mapped (episodes, T, ...) arrays behind one index; only array[i, ...] indexing."""
    def __init__(self, parts):
        self.parts = [(a, i) for a, idx in parts for i in idx]
        self.shape = (len(self.parts), max(a.shape[1] for a, _ in parts), *parts[0][0].shape[2:])
        self.dtype = parts[0][0].dtype

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        a, i = self.parts[int(key[0])]
        return a[(i, *key[1:])]


def extra_episodes(dataset_dir):
    path, group = GROUP.rsplit(':', 1)
    wanted = json.load(open(path))[group]
    by_split = {}
    for split, name in wanted:
        names = [e['episode'] for e in csv.DictReader(open(os.path.join(dataset_dir, split, 'episodes.csv')))]
        if split == 'train' or name not in names:
            raise ValueError(f'{name} is not an episode of the {split} split (or already training data)')
        by_split.setdefault(split, []).append(names.index(name))
    return by_split


def init(self, dataset_dir, camera_names, norm_stats, mode, *args, **kwargs):
    plain_init(self, dataset_dir, camera_names, norm_stats, mode, *args, **kwargs)
    if mode != 'train':
        return
    if self.residual is not None or self.background_masks:
        raise ValueError('extra episodes are not implemented with residual tokens or background masks')
    extra = extra_episodes(dataset_dir)
    joints, lengths, images, regions = [(self.joints, range(len(self.lengths)))], [self.lengths], {c: [(a, range(len(self.lengths)))] for c, a in self.images.items()}, \
        {c: {r: [(a, range(len(self.lengths)))] for r, a in m.items()} for c, m in self.region_masks.items()}
    for split, idx in extra.items():
        d = os.path.join(dataset_dir, split)
        st = np.load(os.path.join(d, 'robot_states.npy'), mmap_mode='r'); n = utils.episode_lengths(d, st)
        joints.append((st, idx)); lengths.append(n[idx])
        for cam in images:
            images[cam].append((np.load(os.path.join(d, f'{cam}.npy'), mmap_mode='r'), idx))
            for region in regions.get(cam, {}):
                regions[cam][region].append((np.load(os.path.join(d, f'{cam}_{utils.REGION_FILES[region]}.packbits.npy'), mmap_mode='r'), idx))
    before = len(self.lengths)
    self.joints, self.lengths = Concat(joints), np.concatenate(lengths)
    self.images = {c: Concat(p) for c, p in images.items()}
    self.region_masks = {c: {r: Concat(p) for r, p in m.items()} for c, m in regions.items()}
    if self.tactile_aug is not None:
        self.tactile_baselines = episode_baselines(self.joints, self.lengths)
        if self.empty_pattern is not None:
            self.tactile_baselines = self.empty_pattern.apply(self.tactile_baselines)
        self.tactile_offset_sd = self.tactile_baselines.std(axis=0)
    print(f'training episodes {before} + {len(self.lengths) - before} extra ({GROUP}): ' + ', '.join(f'{s} {i}' for s, i in extra.items()))


if __name__ == '__main__':
    utils.EpisodicDataset.__init__ = init
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
