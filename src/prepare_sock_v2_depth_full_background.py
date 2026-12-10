"""Build ACT sock/foot relative-depth channels from v2 RGB and corrected masks."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

from utils import EpisodicDataset, augment_background_luma, get_norm_stats

PROJECT = Path(__file__).resolve().parents[1]
KEY = 'sock_regrasping_dataset_v2'
BASE = PROJECT / 'dataset/prepro_data'
SOURCE = BASE / (KEY + '_full_background_aug')
DEST = BASE / (KEY + '_depth_mask_luma_full_background_aug')
RAW = PROJECT / 'dataset/raw_data' / KEY
DEPTH_ROOT = PROJECT.parents[1] / 'ShareSet/Depth-Anything-V2'
SHARED = ('robot_states.npy', 'episode_end.npy', 'camera_right_arms.packbits.npy',
          'camera_right_background.packbits.npy')
SPLITS = ('train', 'test', 'eval')


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def load_depth(root, device):
    checkpoint = root / 'checkpoints/depth_anything_v2_vits.pth'
    sys.path.insert(0, str(root))
    from depth_anything_v2.dpt import DepthAnythingV2
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model.to(device).eval(), hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def source_signature(rows):
    signature = hashlib.sha256()
    for split in SPLITS:
        for n, row in rows[split].items():
            for t in range(row['start'], row['end']):
                path = RAW / split / n / 'camera_right' / f'{t}.png'
                stat = path.stat()
                signature.update(f'{split}/{n}/{t}/{stat.st_ino}/{stat.st_size}/{stat.st_mtime_ns}\n'.encode())
        for f in ('camera_right.npy', *SHARED):
            stat = (SOURCE / split / f).stat()
            signature.update(f'{split}/{f}/{stat.st_ino}/{stat.st_size}/{stat.st_mtime_ns}\n'.encode())
    return signature.hexdigest()


@torch.inference_mode()
def cache_episode(cache, model, session, bounds):
    # Keep raw float samples until the global training range is known.
    name = session.name
    dest = cache / f'{name}.npy'
    metadata = cache / f'{name}.json'
    length = bounds['end'] - bounds['start']
    if metadata.exists() and dest.exists():
        if np.load(dest, mmap_mode='r').shape != (length, 240, 320):
            raise ValueError(f'Unexpected cached shape for {session}')
        return json.loads(metadata.read_text())
    temp = dest.with_suffix('.partial.npy')
    sampled = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float32, shape=(length, 240, 320))
    low, high = float('inf'), -float('inf')
    for i, frame in enumerate(range(bounds['start'], bounds['end'])):
        path = session / 'camera_right' / f'{frame}.png'
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read {path}')
        depth = model.infer_image(image, input_size=518)
        if depth.shape != image.shape[:2] or not np.isfinite(depth).all():
            raise ValueError(f'Invalid depth for {path}')
        low = min(low, float(depth.min()))
        high = max(high, float(depth.max()))
        sampled[i] = np.asarray(Image.fromarray(depth).resize((320, 240), Image.Resampling.NEAREST))
    sampled.flush()
    del sampled
    os.replace(temp, dest)
    summary = {'min': low, 'max': high}
    write_json(metadata, summary)
    return summary


def build_split(split, rows, cache, output, low, high):
    src = SOURCE / split
    out = output / split
    out.mkdir()
    for filename in SHARED:
        shutil.copyfile(src / filename, out / filename)
    clean = np.load(src / 'camera_right.npy', mmap_mode='r')
    arms = np.load(out / 'camera_right_arms.packbits.npy', mmap_mode='r')
    bg = np.load(out / 'camera_right_background.packbits.npy', mmap_mode='r')
    lengths = [r['end'] - r['start'] for r in rows.values()]
    np.testing.assert_array_equal(np.load(out / 'episode_end.npy'), np.cumsum(lengths))
    if clean.shape != (len(rows), max(lengths), 240, 320, 3) or clean.dtype != np.uint8:
        raise ValueError(f'Invalid source image array for {split}')
    packed = np.lib.format.open_memmap(out / 'camera_right.npy', mode='w+', dtype='uint8', shape=clean.shape)
    for i, (name, length) in enumerate(zip(rows, lengths)):
        depth = np.load(cache / f'{name}.npy', mmap_mode='r')
        for begin in range(0, length, 16):
            sl = slice(begin, min(begin + 16, length))
            source = clean[i, sl]
            binary = source[..., :2]
            if not np.all((binary == 0) | (binary == 255)):
                raise ValueError(f'{name}: invalid binary mask')
            protected = np.packbits(np.any(binary != 0, axis=-1), axis=-1) | arms[i, sl]
            np.testing.assert_array_equal(bg[i, sl], ~protected)
            quantized = (np.clip((depth[sl] - low) / (high - low), 0, 1) * 255).astype('uint8')
            packed[i, sl, ..., :2] = np.where(binary != 0, quantized[..., None], 0)
            packed[i, sl, ..., 2] = source[..., 2]
        # Newly allocated mmap padding is zero.
    packed.flush()
    del packed
    stored = np.load(out / 'camera_right.npy', mmap_mode='r')
    hist = np.zeros((2, 256), dtype='int64')
    for i, (name, length) in enumerate(zip(rows, lengths)):
        depth = np.load(cache / f'{name}.npy', mmap_mode='r')
        for first in range(0, length, 24):
            sl = slice(first, min(length, first + 24))
            quantized = (np.clip((depth[sl] - low) / (high - low), 0, 1) * 255).astype('uint8')
            for c in range(2):
                mask = clean[i, sl, ..., c] != 0
                values = stored[i, sl, ..., c]
                np.testing.assert_array_equal(values, np.where(mask, quantized, 0))
                hist[c] += np.bincount(values[mask], minlength=256)
            np.testing.assert_array_equal(stored[i, sl, ..., 2], clean[i, sl, ..., 2])
        if np.any(stored[i, length:]) or np.any(bg[i, length:]):
            raise ValueError(f'{name}: invalid padding')
    if (np.count_nonzero(hist, axis=1) < 2).any():
        raise ValueError(f'{split}: depth channel lost its variation')
    return {'episodes': len(rows), 'frames': sum(lengths),
            'distinct_depth_values_in_masks': np.count_nonzero(hist, axis=1).tolist()}


def preview(output):
    states = get_norm_stats(output)
    for split in SPLITS:
        ds = EpisodicDataset(str(output), ['camera_right'], states, split, action_horizon=50)
        img, qpos, actions, pad = ds[0]
        if img.shape != (1, 3, 240, 320) or actions.shape != (50, 216):
            raise ValueError(f'ACT loader failed for {split}')
        if bool(ds.background_masks) != (split == 'train'):
            raise ValueError(f'Unexpected augmentation mode for {split}')
    from PIL import ImageDraw
    data = np.load(output / 'train/camera_right.npy', mmap_mode='r')
    masks = np.load(output / 'train/camera_right_background.packbits.npy', mmap_mode='r')
    sheet = Image.new('RGB', (1280, 504))
    draw = ImageDraw.Draw(sheet)
    for j, title in enumerate(['Clean luminance', 'Sock relative depth', 'Foot relative depth', 'Augmented luminance']):
        draw.text((320*j+7, 5), title, fill='white')
    torch.manual_seed(0)
    length = int(np.load(output / 'train/episode_end.npy')[0])
    for i, t in enumerate([0, length//2]):
        original = data[0, t]
        image = torch.from_numpy(original.copy()).permute(2, 0, 1).float()/255
        bg = np.unpackbits(masks[0,t], axis=-1).astype(bool)
        for _ in range(100):
            augment_background_luma(image, masks[0,t])
            aug = (image.numpy()*255).round().astype('uint8')
            if np.any(aug[2] != original[...,2]):
                break
        else:
            raise ValueError('Could not verify training noise')
        np.testing.assert_array_equal(aug[:2], original[...,:2].transpose(2,0,1))
        np.testing.assert_array_equal(aug[2][~bg], original[...,2][~bg])
        for j, a in enumerate([original[...,2], original[...,0], original[...,1], aug[2]]):
            sheet.paste(Image.fromarray(a), (320*j,24+240*i))
    sheet.save(output / 'preview.png')


def build(device):
    raw_config = RAW.parent / 'dataset_Inoue.yaml'
    rows = yaml.safe_load(raw_config.read_text())[KEY]
    source_info = json.loads((SOURCE / 'dataset.json').read_text())
    for s in SPLITS:
        manifest_rows = [(r['name'], r['start'], r['end']) for r in source_info['splits'][s]]
        expected = [(n, r['start'], r['end']) for n,r in rows[s].items()]
        if manifest_rows != expected:
            raise ValueError(f'{s}: YAML and full-background input disagree')
    model, checksum = load_depth(DEPTH_ROOT, device)
    signature = source_signature(rows)
    cache = BASE / f'.{DEST.name}.cache'
    cache.mkdir(exist_ok=True)
    # Lock the directory itself to prevent concurrent writers.
    lock = os.open(cache, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if DEST.exists():
            raise FileExistsError(DEST)
        spec = {'source_signature': signature, 'checkpoint_sha256': checksum, 'input_size': 518,
                'device': device.type, 'torch': str(torch.__version__)}
        stamp = cache / 'source.json'
        if stamp.exists() and json.loads(stamp.read_text()) != spec:
            raise ValueError(f'Source or execution environment changed. Move {cache} aside before restarting.')
        write_json(stamp, spec)
        training_ranges = []
        for s in SPLITS:
            for i,(name,b) in enumerate(rows[s].items(),1):
                bounds = cache_episode(cache, model, RAW / s / name, b)
                if s == 'train':
                    training_ranges.append(bounds)
                print(f'{s} {i}/{len(rows[s])} {name}', flush=True)
        del model
        low = min(r['min'] for r in training_ranges)
        high = max(r['max'] for r in training_ranges)
        if not high > low:
            raise ValueError('Empty training depth range')
        with tempfile.TemporaryDirectory(prefix='.prepare-depth-', dir=BASE) as temporary:
            output = Path(temporary) / 'dataset'
            output.mkdir()
            summary = {s: build_split(s,rows[s],cache,output,low,high) for s in SPLITS}
            write_json(output/'depth.json', {'depth_min': low, 'depth_max': high})
            info = {'source': str(SOURCE.relative_to(PROJECT)), 'source_intervals': str(raw_config.relative_to(PROJECT)),
                    'image_mode': 'sock_foot_depth_luma', 'channels': ['sock_depth','foot_depth','luminance'],
                    'depth_model': 'Depth Anything V2 ViT-S', 'depth_range_fit': 'Native-resolution depth extrema across all training frames in the YAML intervals.',
                    'depth_range': 'depth.json', 'depth_generation': spec, 'augmentation': source_info['augmentation'],
                    'protected_objects': ['sock','foot','left arm including gripper','right arm including gripper'],
                    'splits': source_info['splits'], 'summary': summary}
            write_json(output/'dataset.json',info)
            preview(output)
            if source_signature(rows) != signature or yaml.safe_load(raw_config.read_text())[KEY] != rows:
                raise RuntimeError('Input changed during generation')
            if DEST.exists():
                raise FileExistsError(DEST)
            output.rename(DEST)
        shutil.rmtree(cache)
        print(f'Completed: {DEST}\n{summary}', flush=True)
    finally:
        os.close(lock)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable on this terminal')
    if args.device == 'cpu' and torch.cuda.is_available():
        parser.error('To use CPU on a CUDA machine, set CUDA_VISIBLE_DEVICES="" first (ShareSet selects CUDA automatically).')
    torch.set_num_threads(8 if args.device == 'cpu' else 2)
    cv2.setNumThreads(1)
    build(torch.device(args.device))
