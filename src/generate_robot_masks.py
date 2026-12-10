"""Generate robot (arms, grippers, torso) masks with the SAM 2 camera tracker.

Every episode starts with both arms in the same initial pose, so one fixed point prompt per object
(src/prompts/robot_start_pose.json) seeds the tracker on the start frame. Negatives are the other
points of the paired arm/gripper (negative_pairs) plus interior points of the episode's sock/foot masks, which must exist.
The forearms (red cover + white link) are mostly outside the start frame and enter from the image sides
later, so the start prompt cannot cover them. A second pass seeds each forearm on the frame where its red
cover is largest (red pixels not claimed by the first pass, in that side's outer image band) with a box from
the cover to the image side/bottom, and tracks it forward to the end and backward to the start.
Written per frame in [start, end), 1-bit PNG at camera resolution, sock/foot pixels removed:
  camera_right_mask/robot_mask    union of arms, grippers and torso
  camera_right_mask/gripper_mask  union of both grippers (protected region for augmentation)

  check prompts (start frames only, CPU is fine):
      python src/generate_robot_masks.py --check 10 --device cpu
  generate (GPU):
      python src/generate_robot_masks.py
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import generate_sock_masks as G

ROOT = G.ROOT
ROBOT = {'left_arm': 3, 'left_gripper': 4, 'right_arm': 5, 'right_gripper': 6, 'torso': 7}
OUTPUTS = {'robot_mask': tuple(ROBOT), 'gripper_mask': ('left_gripper', 'right_gripper')}
FOREARMS = {'left_forearm': 8, 'right_forearm': 9}
FOREARM_BAND = 0.3      # outer fraction of the image width searched for each side's red cover
FOREARM_MIN_AREA = 2000  # red pixels (camera resolution) needed to seed a forearm
FOREARM_REACH = 31       # px: a forearm component must come this close to its own arm's mask
ARM_OF = {'left_forearm': 'left_arm', 'right_forearm': 'right_arm'}
COLORS = {'left_forearm': (0, 200, 0), 'right_forearm': (0, 120, 255), 'left_arm': (255, 80, 80), 'left_gripper': (255, 220, 0), 'right_arm': (80, 80, 255),
          'right_gripper': (0, 220, 255), 'torso': (200, 0, 200)}


def load_prompts(path):
    spec = json.loads(path.read_text())
    if set(spec['objects']) != set(ROBOT):
        raise ValueError(f'{path}: objects must be {sorted(ROBOT)}')
    return spec


def episode_prompts(spec, folder, start):
    garment = G.read_mask(folder, 'sock', start)
    body = G.read_mask(folder, 'foot', start)
    scene_negatives = G.deep_points(garment, 2) + G.deep_points(body, 2)
    prompts = {}
    for obj in ROBOT:
        pos = [tuple(map(float, p)) for p in spec['objects'][obj]]
        # Only arm<->own gripper negatives: cross-object negatives everywhere made SAM 2 masks patchy.
        neg = [tuple(map(float, p)) for other in spec.get('negative_pairs', {}).get(obj, []) for p in spec['objects'][other]]
        neg += scene_negatives
        prompts[obj] = (np.array(pos + neg, np.float32), np.array([1] * len(pos) + [0] * len(neg), np.int32))
    return prompts, garment | body


def red_cover(bgr, free, side):
    """Largest red component in the side's outer band among `free` pixels: (area, centroid, bbox)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = ((h >= 165) | (h <= 4)) & (s > 90) & (v > 30) & free
    band = int(red.shape[1] * FOREARM_BAND)
    if side == 'left_forearm':
        red[:, band:] = False
    else:
        red[:, :-band] = False
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    if n < 2:
        return 0, None, None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, hgt, area = stats[i]
    return int(area), tuple(map(float, centroids[i])), (int(x), int(y), int(x + w), int(y + hgt))


def attached(mask, arm):
    """Components of `mask` that touch the dilated arm mask. When the forearm leaves the frame SAM 2
    tends to jump to another white object at the image edge; that one is not attached to the arm."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    near = cv2.dilate(arm.astype(np.uint8), np.ones((FOREARM_REACH, FOREARM_REACH), np.uint8)) > 0
    keep = np.unique(labels[near & mask])
    return np.isin(labels, keep[keep > 0])


def forearm_prompt(side, seed, shape, negatives):
    """Red-cover centroid + a box from the cover to the image side and bottom (the forearm hangs down
    toward the shoulder below the frame), plus negatives on the torso/arm already tracked."""
    area, (cx, cy), (x0, y0, x1, y1) = seed
    height, width = shape
    box = [(0, y0 - 20), (x1 + 20, height - 1)] if side == 'left_forearm' else [(x0 - 20, y0 - 20), (width - 1, height - 1)]
    points = [(cx, cy)] + box + negatives
    labels = [1, 2, 3] + [0] * len(negatives)
    return np.array(points, np.float32), np.array(labels, np.int32)


def overlay(folder, frame, masks, scene):
    bgr = cv2.imread(str(folder / 'camera_right' / f'{frame}.png'), cv2.IMREAD_COLOR)
    view = bgr.copy()
    for obj, mask in masks.items():
        view[mask & ~scene] = COLORS[obj][::-1]
    out = cv2.resize(cv2.addWeighted(bgr, 0.5, view, 0.5, 0), (320, 240), interpolation=cv2.INTER_AREA)
    cv2.putText(out, str(frame), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def sheet(tiles, columns=4):
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    return np.concatenate([np.concatenate(tiles[i:i + columns], 1) for i in range(0, len(tiles), columns)], 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset-key', default='sock_regrasping_dataset_v4')
    parser.add_argument('--prompts', type=Path, default=ROOT / 'src/prompts/robot_start_pose.json')
    parser.add_argument('--sam2-root', type=Path, default=ROOT.parents[1] / 'ShareSet/sam2_realtime')
    parser.add_argument('--sam2-config', default='sam2_hiera_s.yaml')
    parser.add_argument('--sam2-checkpoint', type=Path)
    parser.add_argument('--device', default='cuda:0', help="'cpu' works for --check (about 1 s per episode)")
    parser.add_argument('--threshold', type=float, default=0.2)
    parser.add_argument('--check', type=int, default=0, metavar='N',
                        help='Only segment the start frame of N episodes spread over dates/conditions; write a sheet')
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--redo', action='store_true', help='Replace robot/gripper masks made earlier by this script')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = args.report or ROOT / 'output' / f"robot_masks_{args.dataset_key.rsplit('_', 1)[-1]}"
    (report / 'sheets').mkdir(parents=True, exist_ok=True)

    spec = load_prompts(args.prompts)
    raw = ROOT / 'dataset/raw_data' / args.dataset_key
    eps = [(s, n, a, b, raw / s / n) for s, n, a, b in G.episodes(args.dataset_key)]
    missing = [n for s, n, a, b, f in eps if not G.has_masks(f, a, b)]
    if missing:
        raise SystemExit(f'{len(missing)} episodes lack sock/foot masks (e.g. {missing[0]}); run generate_sock_masks.py first')
    if args.only:
        eps = [e for e in eps if e[1] in args.only]
    if args.check:
        groups = {}
        for e in eps:
            groups.setdefault((e[1][:10], G.condition(e[1])), []).append(e)
        eps = [g[0] for g in groups.values()] + [g[-1] for g in groups.values() if len(g) > 1]
        eps = eps[:args.check]
    elif not args.redo:
        eps = [e for e in eps if not (e[4] / 'camera_right_mask/robot_mask').is_dir()]
    print(f'{len(eps)} episodes ({"check" if args.check else "generate"}) on {args.device}', flush=True)

    predictor = G.build_predictor(args.sam2_root.resolve(), args.sam2_config,
                                  args.sam2_checkpoint or args.sam2_root / 'checkpoints/sam2_hiera_small.pt', args.device)
    tiles, rows = [], []
    for k, (split, name, start, end, folder) in enumerate(eps):
        prompt, scene = episode_prompts(spec, folder, start)
        if args.check:
            _, masks = next(G.track(predictor, folder, start, start + 1, prompt, args.threshold, ROBOT))
            tiles.append(overlay(folder, start, masks, scene))
            print(f'[{k + 1}/{len(eps)}] {name}', {o: round(float(m.mean()), 4) for o, m in masks.items()}, flush=True)
            continue
        stage = folder / 'camera_right_mask/.robot_generating'
        shutil.rmtree(stage, ignore_errors=True)
        for out in OUTPUTS:
            (stage / out).mkdir(parents=True)
        areas = {obj: [] for obj in ROBOT}
        seeds = {side: (0, None, None, None) for side in FOREARMS}
        picks = set(np.linspace(start, end - 1, 8).astype(int).tolist())
        tracked, arms = {}, {}
        for t, masks in G.track(predictor, folder, start, end, prompt, args.threshold, ROBOT):
            scene_t = G.read_mask(folder, 'sock', t) | G.read_mask(folder, 'foot', t)
            for out, objs in OUTPUTS.items():
                union = np.logical_or.reduce([masks[o] for o in objs]) & ~scene_t
                Image.fromarray(union).save(stage / out / f'{t}.png')
            for obj in ROBOT:
                areas[obj].append(float(masks[obj].mean()))
            bgr = cv2.imread(str(folder / 'camera_right' / f'{t}.png'), cv2.IMREAD_COLOR)
            free = ~(np.logical_or.reduce(list(masks.values())) | scene_t)
            for side in FOREARMS:
                area, centroid, box = red_cover(bgr, free, side)
                if area > seeds[side][0]:
                    arm = masks['left_arm' if side == 'left_forearm' else 'right_arm']
                    negatives = G.deep_points(masks['torso'] & ~scene_t, 2) + G.deep_points(arm & ~scene_t, 2)
                    seeds[side] = (area, centroid, box, (t, negatives, bgr.shape[:2]))
            arms[t] = {side: np.packbits(masks[arm]) for side, arm in ARM_OF.items()}
            if t in picks:
                tracked[t] = masks
        # Second pass: forearms, seeded where their red cover is largest, tracked both ways from there.
        forearm, visible = {}, {side: set() for side in FOREARMS}
        for side, obj_id in FOREARMS.items():
            area, centroid, box, info = seeds[side]
            if area < FOREARM_MIN_AREA:
                continue
            key, negatives, shape = info
            side_prompt = {side: forearm_prompt(side, (area, centroid, box), shape, negatives)}
            for frames in (range(key, end), range(key, start - 1, -1)):
                for t, masks in G.track(predictor, folder, start, end, side_prompt, args.threshold, {side: obj_id}, frames):
                    arm = np.unpackbits(arms[t][side], count=masks[side].size).reshape(masks[side].shape).astype(bool)
                    masks[side] = attached(masks[side], arm)
                    if masks[side].any():
                        visible[side].add(t)
                        forearm[t] = forearm.get(t, False) | masks[side]
                    if t in tracked:
                        tracked[t] = {**tracked[t], side: masks[side]}
        for t, mask in forearm.items():
            scene_t = G.read_mask(folder, 'sock', t) | G.read_mask(folder, 'foot', t)
            path = stage / 'robot_mask' / f'{t}.png'
            Image.fromarray((np.array(Image.open(path)) > 0) | (mask & ~scene_t)).save(path)
        ep_tiles = [overlay(folder, t, masks, G.read_mask(folder, 'sock', t) | G.read_mask(folder, 'foot', t))
                    for t, masks in sorted(tracked.items())]
        cv2.imwrite(str(report / 'sheets' / f'{name}.jpg'), sheet(ep_tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for out in OUTPUTS:
            final = folder / 'camera_right_mask' / out
            if final.exists():
                if not args.redo:
                    raise FileExistsError(final)
                shutil.rmtree(final)
            (stage / out).rename(final)
        stage.rmdir()
        row = {'split': split, 'episode': name, 'frames': end - start}
        for side in FOREARMS:
            info = seeds[side][3]
            row[f'{side}_seed_frame'] = info[0] if seeds[side][0] >= FOREARM_MIN_AREA else ''
            row[f'{side}_frames'] = len(visible[side])

        for obj, a in areas.items():
            a = np.array(a)
            row[f'{obj}_start_area'] = round(float(a[0]), 4)
            row[f'{obj}_empty_frames'] = int((a == 0).sum())
            row[f'{obj}_max_area_ratio'] = round(float(a.max() / max(a[0], 1e-4)), 2)
        rows.append(row)
        print(f'[{k + 1}/{len(eps)}]', row, flush=True)
    if args.check:
        path = report / 'check_start_frames.jpg'
        cv2.imwrite(str(path), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f'Wrote {path}')
    elif rows:
        path = report / 'summary.csv'
        old = list(csv.DictReader(path.open())) if path.exists() else []
        done = {r['episode'] for r in rows}
        rows = [r for r in old if r['episode'] not in done] + rows
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[-1]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'Wrote {path}')


if __name__ == '__main__':
    main()
