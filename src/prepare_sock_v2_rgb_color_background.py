"""Materialize v2 or combined v1/v2 RGB observations with recolored train backgrounds."""
import argparse
import csv
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from lab_background import lightness_table, recolor

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / 'dataset/raw_data'
SIZE = (320, 240)
SEED = 0


def decode(path):
    with Image.open(path) as raw:
        rgb = raw.convert('RGB')
        # Check frame identity against the luminance saved alongside the segmentations.
        luma = rgb.convert('L').resize(SIZE, Image.Resampling.BILINEAR)
        return np.array(rgb.resize(SIZE, Image.Resampling.BILINEAR)), np.array(luma)


def build_split(split, rows, source, out, pool, rng, preview, lab_table):
    target = out / split
    target.mkdir()
    src = source / split
    for name in ('episode_end.npy', 'robot_states.npy'):
        shutil.copyfile(src / name, target / name)
    masks = np.load(src / 'camera_right_background.packbits.npy', mmap_mode='r')
    arms = np.load(src / 'camera_right_arms.packbits.npy', mmap_mode='r')
    reference = np.load(src / 'camera_right.npy', mmap_mode='r')
    lengths = [r['end'] - r['start'] for r in rows]
    np.testing.assert_array_equal(np.cumsum(lengths), np.load(target / 'episode_end.npy'))
    frames = np.lib.format.open_memmap(target / 'camera_right.npy', mode='w+', dtype=np.uint8, shape=reference.shape)
    assert frames.shape == (len(rows), max(lengths), SIZE[1], SIZE[0], 3)
    painted = 0
    colors = set()
    max_lightness_error = 0.
    lightness_error_sum = 0.
    background_pixels = 0
    with (target / 'frame_colors.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['session','raw_frame','painted','red','green','blue'])
        for ep, row in enumerate(rows):
            length = lengths[ep]
            version = row.get('version', 'v2')
            rawdir = RAW_ROOT / f'sock_regrasping_dataset_{version}' / split / row['name'] / 'camera_right'
            paths = (rawdir / f'{k}.png' for k in range(row['start'],row['end']))
            for t,(rgb,luma) in enumerate(pool.map(decode,paths)):
                ref = reference[ep,t]
                if not np.array_equal(luma,ref[...,2]):
                    raise ValueError(f'RGB/mask frame mismatch: {rawdir}, frame {row["start"]+t}')
                protected = np.packbits(ref[...,:2].any(axis=-1),axis=-1) | arms[ep,t]
                bits = masks[ep,t]
                if not np.array_equal(~protected,bits):
                    raise ValueError(f'Foreground mask mismatch: {row["name"]}, step {t}')
                paint = split == 'train' and rng.random() < 0.90
                color = rng.integers(0,256,size=3,dtype=np.uint8) if paint else ()
                dest = frames[ep,t]
                dest[:] = rgb
                if paint:
                    bg = np.unpackbits(bits,axis=-1).astype(bool)
                    if lab_table is None:
                        fill = color
                    else:
                        fill, error = recolor(rgb, color, lab_table)
                        max_lightness_error = max(max_lightness_error, error.max(where=bg, initial=0.))
                        lightness_error_sum += error.sum(where=bg, dtype=np.float64)
                        background_pixels += int(bg.sum())
                        if max_lightness_error > 0.4:
                            raise ValueError(f'CIELAB lightness changed by {max_lightness_error}')
                    np.copyto(dest,fill,where=bg[...,None])
                    if np.any(np.any(dest != rgb,axis=-1) & ~bg) or np.any(np.any(dest != fill,axis=-1) & bg):
                        raise ValueError(f'Incorrect color composite: {row["name"]}, step {t}')
                    colors.add(tuple(color))
                    painted += 1
                    if row.get('source_index', ep) in (0,10,20,30) and t >= length//3 and ep not in preview:
                        preview[ep] = (rgb.copy(), dest.copy(), row['name'], row['start']+t)
                elif not np.array_equal(dest,rgb):
                    raise ValueError('Clean frame mismatch')
                writer.writerow([row['name'],row['start']+t,int(paint),*(color if paint else ('','',''))])
            if np.any(frames[ep,length:]):
                raise ValueError('Nonzero padding')
            print(split,ep+1,'/',len(rows),flush=True)
    frames.flush()
    summary = dict(episodes=len(rows),frames=sum(lengths),painted=painted,clean=sum(lengths)-painted,
                   distinct_colors=len(colors))
    if background_pixels:
        summary.update(background_pixels=background_pixels, max_abs_delta_Lstar=float(max_lightness_error),
                       mean_abs_delta_Lstar=lightness_error_sum / background_pixels)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-v1', action='store_true')
    parser.add_argument('--lab-chroma', action='store_true',
                        help='Keep original background L* and use the sampled color for a* and b*')
    args = parser.parse_args()
    versions = ('v1', 'v2') if args.include_v1 else ('v2',)
    key = 'sock_regrasping_dataset_' + '_'.join(versions)
    source = ROOT / 'dataset/prepro_data' / (key + '_full_background_aug')
    dest = source.with_name(key + ('_rgb_lab_background' if args.lab_chroma else '_rgb_color_background'))
    if dest.exists():
        raise FileExistsError(dest)
    manifest = json.loads((source / 'dataset.json').read_text())
    splits = manifest['splits']
    bounds = yaml.safe_load((RAW_ROOT / 'dataset_Inoue.yaml').read_text())
    for split, rows in splits.items():
        expected = [(version, name, span['start'], span['end']) for version in versions
                    for name, span in bounds['sock_regrasping_dataset_' + version][split].items()]
        if [(r.get('version', 'v2'), r['name'], r['start'], r['end']) for r in rows] != expected:
            raise ValueError(f'{split} mask manifest differs from raw dataset intervals')
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.'+dest.name+'-') as tmp:
        out = Path(tmp) / dest.name
        out.mkdir()
        rng = np.random.default_rng(SEED)
        preview = {}
        lab_table = lightness_table() if args.lab_chroma else None
        with ThreadPoolExecutor(max_workers=8) as pool:
            summary = {s:build_split(s,splits[s],source,out,pool,rng,preview,lab_table) for s in ('train','test','eval')}
        sheet = Image.new('RGB',(640,264*len(preview)),'white')
        draw = ImageDraw.Draw(sheet)
        for j,(clean,aug,name,raw_t) in enumerate(preview.values()):
            draw.text((5,264*j+4),f'{name}   frame {raw_t}  |  source RGB',fill='black')
            draw.text((325,264*j+4),'Training RGB',fill='black')
            for x,img in ((0,clean),(320,aug)):
                sheet.paste(Image.fromarray(img),(x,264*j+24))
        sheet.save(out / 'preview.png')
        info = dict(image_mode='rgb', raw_dataset=key, mask_source=str(source.relative_to(ROOT)),
                    seed=SEED, train_probability=.90, protected=['arms','grippers','foot','sock'],
                    augmentation='Materialized once per training frame. Independent uniform RGB bytes, one opaque solid color per frame. Test and eval are clean.',
                    resize='PIL bilinear to 320x240', summary=summary,
                    splits={s:[{k:r[k] for k in ('version','name','start','end') if k in r} for r in rows] for s,rows in splits.items()})
        if args.lab_chroma:
            info['augmentation'] = ('Use each sampled RGB swatch for background CIELAB a*, b*. Keep source '
                                    'L* (D65, 0.1 increments), reducing chroma to fit sRGB before rounding '
                                    'to uint8. frame_colors.csv records swatches. Test and eval are clean.')
        (out / 'dataset.json').write_text(json.dumps(info,indent=2)+'\n')
        os.rename(out,dest)
        print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
