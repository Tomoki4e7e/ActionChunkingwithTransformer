"""Build the v4 RGB dataset for ACT from dataset/raw_data/sock_regrasping_dataset_v4.

Output: dataset/prepro_data/sock_regrasping_dataset_v4_rgb/{train,test,eval}/
  camera_right.npy               uint8 (episodes, max_len, 240, 320, 3), RGB, bilinear, zero padded
  robot_states.npy               float64 (episodes, max_len, 216): angle 18, external torque 18
                                 (Savitzky-Golay 30/2), tactile 180 (15/2); same recipe as v1/v2
  episode_end.npy                cumulative real-frame counts
  camera_right_sock.packbits.npy uint8 (episodes, max_len, 240, 40), nearest-resized masks packed on width
  camera_right_foot.packbits.npy (same), for mask-guided augmentation (stages B/C); not read by the loader yet
  episodes.csv                   order of episodes in the arrays
plus dataset.json at the top.

Masks are deliberately not named *_background.packbits.npy: EpisodicDataset treats that name as the
luminance-mask augmentation of the sock_foot_luma inputs and would apply it to RGB.

  python src/prepare_sock_v4_rgb.py            # refuses to overwrite an existing output
  python src/prepare_sock_v4_rgb.py --overwrite
  python src/prepare_sock_v4_rgb.py --add-masks robot gripper   # after generate_robot_masks.py
"""
import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
KEY = 'sock_regrasping_dataset_v4'
RAW = ROOT / 'dataset/raw_data' / KEY
YAML_PATH = ROOT / 'dataset/raw_data/dataset_Inoue.yaml'
SIZE = (320, 240)  # width, height
SPLITS = ('train', 'test', 'eval')
MASKS = ('sock', 'foot')


def read_states(session):
    angles = pd.read_csv(session / 'angle.csv', header=None).to_numpy()
    torque = pd.read_csv(session / 'external_torque.csv', header=None).to_numpy()
    touch = pd.read_csv(session / 'tactile.csv')
    cols = [c for c in touch if c.startswith(('can0_s1_', 'can1_s1_')) and not c.endswith('_time')]
    tactile = touch[cols].to_numpy()
    if angles.shape[1] != 18 or torque.shape != angles.shape or tactile.shape != (len(angles), 180):
        raise ValueError(f'{session}: unexpected angle/torque/tactile shapes '
                         f'{angles.shape} {torque.shape} {tactile.shape}')
    return np.concatenate((angles, savgol_filter(torque, 30, 2, axis=0),
                           savgol_filter(tactile, 15, 2, axis=0)), axis=1)


def read_frame(session, frame):
    """RGB and packed masks for one frame, checked against the camera resolution."""
    name = f'{frame}.png'
    with Image.open(session / 'camera_right' / name) as image:
        full = image.size
        rgb = np.asarray(image.convert('RGB').resize(SIZE, Image.Resampling.BILINEAR))
    packed = []
    for obj in MASKS:
        with Image.open(session / 'camera_right_mask' / f'{obj}_mask' / name) as image:
            if image.size != full:
                raise ValueError(f'{session}/{obj}_mask/{name}: size {image.size} != camera {full}')
            mask = np.asarray(image.convert('L').resize(SIZE, Image.Resampling.NEAREST)) > 0
        packed.append(np.packbits(mask, axis=-1))
    return rgb, packed


def write_split(split, sessions, out, pool):
    names = list(sessions)
    lengths = np.array([sessions[n]['end'] - sessions[n]['start'] for n in names], dtype=np.int64)
    if not len(lengths) or np.any(lengths < 2):
        raise ValueError(f'{split}: every episode needs at least two frames')
    shape = (len(names), int(lengths.max()))
    dest = out / split
    dest.mkdir(parents=True)
    images = np.lib.format.open_memmap(dest / 'camera_right.npy', mode='w+', dtype=np.uint8,
                                       shape=(*shape, SIZE[1], SIZE[0], 3))
    masks = {obj: np.lib.format.open_memmap(dest / f'camera_right_{obj}.packbits.npy', mode='w+',
                                            dtype=np.uint8, shape=(*shape, SIZE[1], (SIZE[0] + 7) // 8))
             for obj in MASKS}
    states = np.zeros((*shape, 216), dtype=np.float64)
    for i, name in enumerate(names):
        session = RAW / split / name
        start, end = int(sessions[name]['start']), int(sessions[name]['end'])
        recorded = read_states(session)
        if start < 0 or end > len(recorded):
            raise ValueError(f'{session}: interval [{start}, {end}) outside {len(recorded)} recorded steps')
        n = end - start
        states[i, :n] = recorded[start:end]
        for t, (rgb, packed) in enumerate(pool.map(lambda f: read_frame(session, f), range(start, end))):
            images[i, t] = rgb
            for obj, bits in zip(MASKS, packed):
                masks[obj][i, t] = bits
        images[i, n:] = 0
        for obj in MASKS:
            masks[obj][i, n:] = 0
        print(f'{split} {i + 1}/{len(names)} {name} [{start}, {end})', flush=True)
    images.flush()
    for array in masks.values():
        array.flush()
    np.save(dest / 'robot_states.npy', states)
    np.save(dest / 'episode_end.npy', lengths.cumsum())
    with (dest / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'episode', 'start', 'end'])
        writer.writerows([i, n, sessions[n]['start'], sessions[n]['end']] for i, n in enumerate(names))
    return {'episodes': len(names), 'frames': int(lengths.sum()), 'max_len': shape[1]}


def add_masks(out, names, pool):
    """Add camera_right_<name>.packbits.npy (from raw <name>_mask folders) to an existing dataset."""
    for split in SPLITS:
        dest = out / split
        images = np.load(dest / 'camera_right.npy', mmap_mode='r')
        with (dest / 'episodes.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        for name in names:
            final = dest / f'camera_right_{name}.packbits.npy'
            stage = dest / f'.camera_right_{name}.packbits.npy.building'
            packed = np.lib.format.open_memmap(stage, mode='w+', dtype=np.uint8,
                                               shape=(*images.shape[:3], (SIZE[0] + 7) // 8))
            for row in rows:
                i, start, end = int(row['index']), int(row['start']), int(row['end'])
                folder = RAW / split / row['episode'] / 'camera_right_mask' / f'{name}_mask'

                def read(frame):
                    with Image.open(folder / f'{frame}.png') as image:
                        mask = np.asarray(image.convert('L').resize(SIZE, Image.Resampling.NEAREST)) > 0
                    return np.packbits(mask, axis=-1)
                for t, bits in enumerate(pool.map(read, range(start, end))):
                    packed[i, t] = bits
                packed[i, end - start:] = 0
            packed.flush()
            del packed
            os.replace(stage, final)
            print(f'{split}: wrote {final.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT / 'dataset/prepro_data' / f'{KEY}_rgb')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--add-masks', nargs='+', metavar='NAME',
                        help='Only add packed masks to the existing dataset, e.g. --add-masks robot gripper '
                             '(reads camera_right_mask/<NAME>_mask from the raw episodes)')
    args = parser.parse_args()
    if args.add_masks:
        intervals = yaml.safe_load(YAML_PATH.read_text(encoding='utf-8'))[KEY]
        for split in SPLITS:
            for name, span in intervals[split].items():
                for mask in args.add_masks:
                    folder = RAW / split / name / 'camera_right_mask' / f'{mask}_mask'
                    if not all((folder / f'{t}.png').is_file() for t in (span['start'], span['end'] - 1)):
                        raise SystemExit(f'Missing {mask} masks in {folder}')
        with ThreadPoolExecutor(args.workers) as pool:
            add_masks(args.out, args.add_masks, pool)
        return

    intervals = yaml.safe_load(YAML_PATH.read_text(encoding='utf-8'))[KEY]
    # Fail before writing anything if a mask is missing.
    for split in SPLITS:
        for name, span in intervals[split].items():
            for obj in MASKS:
                folder = RAW / split / name / 'camera_right_mask' / f'{obj}_mask'
                missing = [t for t in (span['start'], span['end'] - 1) if not (folder / f'{t}.png').is_file()]
                if missing:
                    raise SystemExit(f'Missing {obj} masks in {folder} (frames {missing}); '
                                     'run src/generate_sock_masks.py first')
    if args.out.exists() and not args.overwrite:
        raise SystemExit(f'{args.out} exists; pass --overwrite to rebuild it')
    stage = args.out.with_name(args.out.name + '.building')
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    summary = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for split in SPLITS:
            summary[split] = write_split(split, intervals[split], stage, pool)
    (stage / 'dataset.json').write_text(json.dumps({
        'source': str(RAW.relative_to(ROOT)), 'intervals': str(YAML_PATH.relative_to(ROOT)),
        'image': {'size_wh': SIZE, 'resize': 'bilinear', 'color': 'RGB'},
        'masks': {'objects': MASKS, 'resize': 'nearest', 'packed_axis': -1},
        'state': '18 angle + 18 external torque (savgol 30,2) + 180 tactile (savgol 15,2)',
        'splits': summary}, indent=2))
    if args.out.exists():
        shutil.rmtree(args.out)
    os.replace(stage, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
