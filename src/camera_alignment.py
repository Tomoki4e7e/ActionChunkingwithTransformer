"""Measure how much the camera view of the robot actually moves, to size the geometric RGB augmentation.

Why: actions are in the robot frame, and the camera is fixed to the robot. Where a garment or body part
appears in the image therefore tells the policy where to reach. A whole-image shift/rotation/scale is
only label-preserving up to the real camera-to-robot misalignment; anything larger also moves the target
relative to the robot and teaches the policy to ignore where it is (docs/rgb_aug_progress.md §7.10-7.11).

What: for the first frame of every episode (robot at its home pose), an affine ECC fit inside a region
that shows only the robot body (no person, no garment), against the median train frame. The spread of
shift, rotation and scale over train/test/eval (and optionally real runs) is the camera misalignment. The
recommended `--rgb_aug_geometry` covers it with a margin (default 1.5x) and a small floor. Nothing here is
task specific: only the robot-fixed region must be chosen once per robot and camera.

  python src/camera_alignment.py --region 70,125,250,240 --online 'output/online/*'
"""
import argparse
import csv
import glob
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def gray(rgb):
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return cv2.GaussianBlur(g, (5, 5), 1)


def fit(reference, image, mask, center):
    """Affine motion of image relative to reference inside mask (ECC warps reference coordinates into the
    image): (dx, dy, rotation deg, scale, correlation) or None. The shift
    is the displacement of `center` (the region centre), so it does not mix in rotation about the origin."""
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(reference, image, warp, cv2.MOTION_AFFINE, criteria, mask, 5)
    except cv2.error:
        return None
    linear = warp[:, :2]
    shift = linear @ np.asarray(center, np.float32) + warp[:, 2] - np.asarray(center, np.float32)
    return (float(shift[0]), float(shift[1]), float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))),
            float(np.sqrt(abs(np.linalg.det(linear)))), float(cc))


def recommend(rows, margin=1.5, floor=(2.0, 0.5, 0.01)):
    """Symmetric ranges that cover the measured spread around the median, times margin, at least floor."""
    a = np.array([r[:4] for r in rows], dtype=np.float64)
    spread = np.abs(a - np.median(a, 0)).max(0)
    shift_x = max(margin * spread[0], floor[0])
    shift_y = max(margin * spread[1], floor[0])
    rotate = max(margin * spread[2], floor[1])
    scale = max(margin * spread[3], floor[2])
    return (f'shift_x={shift_x:.1f},shift_up={shift_y:.1f},shift_down={shift_y:.1f},rotate_deg={rotate:.2f},'
            f'scale={1 - scale:.3f}:{1 + scale:.3f},anchor=0.5:0.5'), spread


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset_dir', type=Path, default=Path('dataset/prepro_data/sock_regrasping_dataset_v4_rgb'))
    parser.add_argument('--camera', default='camera_right')
    parser.add_argument('--splits', nargs='+', default=['train', 'test', 'eval'])
    parser.add_argument('--region', required=True, help='x0,y0,x1,y1 of a robot-only part of the image')
    parser.add_argument('--online', help='Glob of real-run directories with inputs/000000.png')
    parser.add_argument('--margin', type=float, default=1.5)
    parser.add_argument('--min_cc', type=float, default=0.9, help='Drop fits with a lower ECC correlation')
    parser.add_argument('--out', type=Path, help='Optional per-episode CSV')
    args = parser.parse_args()

    frames = []
    for split in args.splits:
        images = np.load(args.dataset_dir / split / f'{args.camera}.npy', mmap_mode='r')
        names = [r['episode'] for r in csv.DictReader((args.dataset_dir / split / 'episodes.csv').open())]
        frames += [(f'demo_{split}', name, images[i, 0]) for i, name in enumerate(names)]
    for d in sorted(glob.glob(args.online)) if args.online else []:
        path = Path(d) / 'inputs' / '000000.png'
        if not path.exists():
            continue
        rgb = np.asarray(Image.open(path).convert('RGB'))
        if rgb[..., 2].mean() > rgb[..., 0].mean() + 40:  # mask visualisations, not camera images
            continue
        frames.append(('online', Path(d).name, rgb))

    x0, y0, x1, y1 = map(int, args.region.split(','))
    reference = np.median(np.stack([gray(f) for g, _, f in frames if g == 'demo_train']), 0).astype(np.float32)
    mask = np.zeros(reference.shape, np.uint8)
    mask[y0:y1, x0:x1] = 1
    rows = []
    for group, name, rgb in frames:
        r = fit(reference, gray(rgb), mask, ((x0 + x1) / 2, (y0 + y1) / 2))
        if r is not None and r[4] >= args.min_cc:
            rows.append((*r, group, name))
    print(f'image {reference.shape[1]}x{reference.shape[0]}, region {args.region}, '
          f'{len(rows)}/{len(frames)} fits with cc >= {args.min_cc}')
    for group in dict.fromkeys(r[5] for r in rows):
        a = np.array([r[:4] for r in rows if r[5] == group])
        print(f'  {group:11s} n={len(a):3d}  dx [{a[:, 0].min():+.1f}, {a[:, 0].max():+.1f}]  '
              f'dy [{a[:, 1].min():+.1f}, {a[:, 1].max():+.1f}] px  rot [{a[:, 2].min():+.2f}, {a[:, 2].max():+.2f}] deg  '
              f'scale [{a[:, 3].min():.3f}, {a[:, 3].max():.3f}]')
    geometry, spread = recommend(rows, args.margin)
    print(f'spread around the median: dx {spread[0]:.1f} px, dy {spread[1]:.1f} px, rot {spread[2]:.2f} deg, '
          f'scale {spread[3]:.3f}')
    print(f'--rgb_aug_geometry {geometry}')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['group', 'name', 'dx', 'dy', 'rot_deg', 'scale', 'cc'])
            writer.writerows([(r[5], r[6], *(round(v, 4) for v in r[:5])) for r in rows])


if __name__ == '__main__':
    main()
