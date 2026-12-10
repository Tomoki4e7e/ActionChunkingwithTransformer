"""Build v2 three-channel composites with relative depth inside the foreground union."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

import prepare_sock_v2_depth_full_background as depth


RGB = depth.BASE / (depth.KEY + '_rgb_lab_background')
DEST = depth.BASE / (depth.KEY + '_union_depth_rgb_lab_background')


def build_split(split, rows, out, cache, model, low, high, preview):
    target = out / split
    target.mkdir()
    for filename in ('robot_states.npy', 'episode_end.npy', 'frame_colors.csv'):
        shutil.copyfile(RGB / split / filename, target / filename)

    def load(root, filename):
        return np.load(root / split / filename, mmap_mode='r')

    rgb = load(RGB, 'camera_right.npy')
    masks = load(depth.SOURCE, 'camera_right.npy')
    arms = load(depth.SOURCE, 'camera_right_arms.packbits.npy')
    background = load(depth.SOURCE, 'camera_right_background.packbits.npy')
    reference = load(depth.DEST, 'camera_right.npy')
    lengths = [r['end'] - r['start'] for r in rows]
    for root in (RGB, depth.SOURCE, depth.DEST):
        np.testing.assert_array_equal(load(root, 'episode_end.npy'), np.cumsum(lengths))
    shape = (len(rows), max(lengths), 240, 320, 3)
    if any(a.shape != shape for a in (rgb, masks, reference)):
        raise ValueError(f'{split}: image shapes differ from expected {shape}')
    frames = np.lib.format.open_memmap(target / 'camera_right.npy', mode='w+', dtype=np.uint8, shape=shape)
    union_pixels = 0
    max_reference_delta = 0
    for i, (row, length) in enumerate(zip(rows, lengths)):
        session = depth.RAW / split / row['name']
        depth.cache_episode(cache, model, session, row)
        cache_path = cache / (session.name + '.npy')
        relative = np.load(cache_path, mmap_mode='r')
        for start in range(0, length, 8):
            sl = slice(start, min(start + 8, length))
            binary = masks[i, sl, ..., :2] != 0
            union_bits = np.packbits(binary.any(axis=-1), axis=-1) | arms[i, sl]
            np.testing.assert_array_equal(union_bits, ~background[i, sl])
            fg = np.unpackbits(union_bits, axis=-1).astype(bool)
            union_pixels += int(fg.sum())
            z = (np.clip((relative[sl] - low) / (high - low), 0, 1) * 255).astype(np.uint8)
            # Existing v2 sock and foot depths independently check frame alignment and range.
            # Allow one 8-bit level for backend rounding at quantization boundaries.
            for channel in (0, 1):
                delta = np.abs(z.astype(np.int16) - reference[i, sl, ..., channel])
                max_reference_delta = max(max_reference_delta, int(delta.max(where=binary[..., channel], initial=0)))
            if max_reference_delta > 1:
                raise ValueError(f'Depth reference mismatch in {split}/{session.name}, offset {start}')
            composite = frames[i, sl]
            color = rgb[i, sl]
            composite[:] = np.where(fg[..., None], z[..., None], color)
            for channel in range(3):
                np.testing.assert_array_equal(composite[..., channel][fg], z[fg])
            np.testing.assert_array_equal(composite[~fg], color[~fg])
            t = length // 2
            if i == 0 and start <= t < sl.stop:
                raw = session / 'camera_right' / f'{row["start"] + t}.png'
                with Image.open(raw) as source:
                    original = source.convert('RGB').resize((320, 240), Image.Resampling.BILINEAR)
                preview.append((split, session.name, row['start'] + t, original,
                                Image.fromarray(fg[t-start].astype(np.uint8) * 255),
                                Image.fromarray(color[t-start]), Image.fromarray(composite[t-start])))
        if np.any(frames[i, length:]):
            raise ValueError(f'{session}: nonzero padded images')
        del relative
        cache_path.unlink()
        print(f'{split} {i+1}/{len(rows)}', flush=True)
    frames.flush()
    return dict(episodes=len(rows), frames=sum(lengths), foreground_pixels=union_pixels,
                max_sock_foot_reference_difference_uint8=max_reference_delta)


def build(device):
    if DEST.exists():
        raise FileExistsError(DEST)
    rgb_info = json.loads((RGB / 'dataset.json').read_text())
    depth_info = json.loads((depth.DEST / 'dataset.json').read_text())
    mask_info = json.loads((depth.SOURCE / 'dataset.json').read_text())
    for split, rows in rgb_info['splits'].items():
        expected = [(r['name'], r['start'], r['end']) for r in rows]
        for info in (mask_info, depth_info):
            if [(r['name'], r['start'], r['end']) for r in info['splits'][split]] != expected:
                raise ValueError(f'{split}: source intervals disagree')
    model, checksum = depth.load_depth(depth.DEPTH_ROOT, device)
    if checksum != depth_info['depth_generation']['checkpoint_sha256']:
        raise ValueError('Depth checkpoint differs from the v2 reference')
    bounds = json.loads((depth.DEST / 'depth.json').read_text())
    with tempfile.TemporaryDirectory(dir=depth.BASE, prefix='.build_union_depth-') as temp:
        cache = Path(temp) / 'cache'
        cache.mkdir()
        out = Path(temp) / 'data'
        out.mkdir()
        preview = []
        summary = {s: build_split(s, rgb_info['splits'][s], out, cache, model,
                                  bounds['depth_min'], bounds['depth_max'], preview) for s in depth.SPLITS}
        sheet = Image.new('RGB', (1280, 268 * len(preview)), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, (split, session, frame, *panels) in enumerate(preview):
            for j, (title, panel) in enumerate(zip(('Source RGB', 'Foreground union', 'RGB background source',
                                                    'Depth / RGB composite'), panels)):
                x, y = 320 * j, 268 * i
                draw.text((x + 4, y), title, fill='black')
                draw.text((x + 4, y + 13), f'{split} {session} [{frame}]', fill='black')
                sheet.paste(panel, (x, y + 28))
        sheet.save(out / 'preview.png')
        depth.write_json(out / 'depth.json', bounds)
        depth.write_json(out / 'dataset.json', dict(
            image_mode='union_depth_rgb', raw_dataset=depth.KEY, presentation='Depth in foreground union, RGB elsewhere',
            foreground=['sock', 'foot', 'both arms including grippers'],
            depth_model=depth_info['depth_model'], checkpoint_sha256=checksum, input_size=518,
            depth_range='depth.json', depth_reference=str(depth.DEST.relative_to(depth.PROJECT)),
            depth_encoding='From original full RGB. Nearest resize to 320x240; fixed train range, clipped and scaled to uint8, repeated in R,G,B.',
            mask_source=str(depth.SOURCE.relative_to(depth.PROJECT)), rgb_source=str(RGB.relative_to(depth.PROJECT)),
            background_augmentation=rgb_info['augmentation'], train_probability=rgb_info['train_probability'],
            seed=rgb_info['seed'], splits=rgb_info['splits'], summary=summary))
        out.rename(DEST)
    print(DEST, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if (args.device == 'cuda') != torch.cuda.is_available():
        parser.error('Select a visible CUDA device, or hide CUDA when using CPU')
    torch.set_num_threads(2 if args.device == 'cuda' else 8)
    cv2.setNumThreads(1)
    build(torch.device(args.device))
