"""Turn real-robot runs (output/online/act_xela_*) into an evaluation split for attention_eval.py
and sensitivity_eval.py.

An online run holds inference.csv (per control step: the 216-d state the policy saw, its
prediction and the command) and, with --save-inputs, inputs/<step>.png (the 320 x 240 RGB model
input). This script writes the same layout as the preprocessed datasets:

  <out>/<split>/camera_right.npy                 (runs, max_steps, 240, 320, 3) uint8
  <out>/<split>/robot_states.npy                 (runs, max_steps, 216) observed states
  <out>/<split>/episode_end.npy, episodes.csv    run lengths; run name, checkpoint, steps
  <out>/<split>/camera_right_{sock,foot,robot,gripper}.packbits.npy   SAM 2 masks
  <out>/sheets/<run>.jpg                         mask overlays to check

Masks are made like the training masks (generate_sock_masks.py / generate_robot_masks.py), on the
input frames upsampled to 1280 x 960:
  sock/foot  prompts from the most similar masked v4 start frame (best of --ref-candidates by
             start-frame IoU against the reference)
  robot      the fixed start-pose prompts (src/prompts/robot_start_pose.json); assumes the run
             starts near the initial pose, check the sheets. Forearms are seeded from their red
             cover and tracked both ways, as in generate_robot_masks.py.
The 'future joints' that sensitivity_eval compares with are what the robot actually did.

  python src/prepare_online_eval.py --runs output/online/act_xela_2026121* --out dataset/online_eval/v4_rgb
  python src/sensitivity_eval.py --fill swap --ckpt <ckpt> --dataset_dir dataset/online_eval/v4_rgb --split online
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import generate_robot_masks as R
import generate_sock_masks as G

ROOT = G.ROOT
# Frames upsampled from 320 x 240 give arm and forearm masks that do not meet at the elbow; with the
# training value (31 px) more than half of the tracked forearm was dropped. 121 px kept 90 % and still
# rejected the corner box (checked on act_xela_20261207_133006_486612).
R.FOREARM_REACH = 121
FULL = (1280, 960)
SMALL = (320, 240)


def load_run(folder):
    """(steps, images (T, 240, 320, 3) RGB uint8, states (T, 216) float32) of one online run."""
    with (folder / 'inference.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(r['step']) for r in rows]
    states = np.array([[float(r[f'observed_{i}']) for i in range(216)] for r in rows], np.float32)
    images = []
    for step in steps:
        path = folder / 'inputs' / f'{step:06d}.png'
        if not path.is_file():
            raise FileNotFoundError(f'{path}: run the controller with --save-inputs')
        image = np.asarray(Image.open(path).convert('RGB'))
        if image.shape[:2] != SMALL[::-1]:
            raise ValueError(f'{path}: expected a {SMALL} model input, got {image.shape}')
        images.append(image)
    return steps, np.stack(images), states


def to_small(mask):
    return cv2.resize(mask.astype(np.uint8), SMALL, interpolation=cv2.INTER_NEAREST) > 0


def to_full(mask):
    return cv2.resize(mask.astype(np.uint8), FULL, interpolation=cv2.INTER_NEAREST) > 0


class Frames:
    """BGR frames at camera resolution, upsampled on demand from the stored model inputs."""

    def __init__(self, images):
        self.images = images

    def __call__(self, t):
        return cv2.resize(cv2.cvtColor(self.images[t], cv2.COLOR_RGB2BGR), FULL, interpolation=cv2.INTER_CUBIC)


def sock_foot(predictor, frames, count, refs, ref_thumbs, candidates, threshold):
    first = cv2.cvtColor(frames(0), cv2.COLOR_BGR2GRAY)
    target = cv2.resize(first, G.THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)
    ranked = sorted(refs, key=lambda e: float(np.mean((ref_thumbs[e[1]] - target) ** 2)))
    best = None
    for ref in ranked[:candidates]:
        prompt, ref_masks = G.prompts(ref[4], ref[2])
        _, masks = next(G.track(predictor, None, 0, 1, prompt, threshold, load=frames))
        score = min(G.iou(masks[o], ref_masks[o]) for o in G.OBJECTS)
        if best is None or score > best[0]:
            best = (score, ref, prompt)
    score, ref, prompt = best
    out = {o: [] for o in G.OBJECTS}
    for t, masks in G.track(predictor, None, 0, count, prompt, threshold, load=frames):
        for o in G.OBJECTS:
            out[o].append(to_small(masks[o]))  # Kept at model resolution: full-size masks would need GBs.
    return out, ref[1], score


def robot(predictor, frames, count, spec, scene, threshold):
    """Robot and gripper masks at camera resolution with sock/foot removed, as generate_robot_masks.py:
    start-pose prompts, then each forearm seeded where its red cover is largest and tracked both ways."""
    negatives = G.deep_points(to_full(scene['sock'][0]), 2) + G.deep_points(to_full(scene['foot'][0]), 2)
    prompt = {}
    for obj in R.ROBOT:
        pos = [tuple(map(float, p)) for p in spec['objects'][obj]]
        neg = [tuple(map(float, p)) for other in spec.get('negative_pairs', {}).get(obj, []) for p in spec['objects'][other]]
        prompt[obj] = (np.array(pos + neg + negatives, np.float32),
                       np.array([1] * len(pos) + [0] * (len(neg) + len(negatives)), np.int32))
    robot_masks, gripper_masks, arms = [], [], []
    seeds = {side: (0, None) for side in R.FOREARMS}
    for t, masks in G.track(predictor, None, 0, count, prompt, threshold, R.ROBOT, load=frames):
        taken = to_full(scene['sock'][t] | scene['foot'][t])
        robot_masks.append(to_small(np.logical_or.reduce([masks[o] for o in R.ROBOT]) & ~taken))
        gripper_masks.append(to_small((masks['left_gripper'] | masks['right_gripper']) & ~taken))
        arms.append({side: np.packbits(masks[arm]) for side, arm in R.ARM_OF.items()})
        free = ~(np.logical_or.reduce(list(masks.values())) | taken)
        bgr = frames(t)
        for side in R.FOREARMS:
            area, centroid, box = R.red_cover(bgr, free, side)
            if area > seeds[side][0]:
                arm = masks[R.ARM_OF[side]]
                neg = G.deep_points(masks['torso'] & ~taken, 2) + G.deep_points(arm & ~taken, 2)
                seeds[side] = (area, (t, R.forearm_prompt(side, (area, centroid, box), bgr.shape[:2], neg)))
    for side, obj_id in R.FOREARMS.items():
        area, info = seeds[side]
        if area < R.FOREARM_MIN_AREA:
            continue
        key, side_prompt = info
        for order in (range(key, count), range(key, -1, -1)):
            for t, masks in G.track(predictor, None, 0, count, {side: side_prompt}, threshold, {side: obj_id},
                                    order, load=frames):
                arm = np.unpackbits(arms[t][side], count=masks[side].size).reshape(masks[side].shape).astype(bool)
                forearm = to_small(R.attached(masks[side], arm))
                robot_masks[t] |= forearm & ~(scene['sock'][t] | scene['foot'][t])
    return robot_masks, gripper_masks


def overlay(rgb, masks, t):
    view = rgb.copy()
    for name, color in (('robot', (80, 80, 255)), ('gripper', (255, 220, 0)), ('sock', (255, 0, 0)), ('foot', (0, 200, 0))):
        view[masks[name]] = color
    out = cv2.addWeighted(rgb, 0.5, view, 0.5, 0)
    cv2.putText(out, str(t), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='output/online/act_xela_* folders')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', default='online')
    parser.add_argument('--dataset-key', default='sock_regrasping_dataset_v4', help='Masked raw dataset for references')
    parser.add_argument('--prompts', type=Path, default=ROOT / 'src/prompts/robot_start_pose.json')
    parser.add_argument('--sam2-root', type=Path, default=ROOT.parents[1] / 'ShareSet/sam2_realtime')
    parser.add_argument('--sam2-config', default='sam2_hiera_s.yaml')
    parser.add_argument('--sam2-checkpoint', type=Path)
    parser.add_argument('--threshold', type=float, default=0.2)
    parser.add_argument('--ref-candidates', type=int, default=5)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    runs, lengths = [], []
    for folder in args.runs:
        if not (folder / 'inference.csv').is_file() or not (folder / 'inputs').is_dir():
            print(f'skip {folder}: needs inference.csv and inputs/ (controller --save-inputs)')
            continue
        if 'mask' in folder.name:
            print(f'skip {folder}: mask-input controller, not an RGB model input')
            continue
        try:
            run = load_run(folder)
        except (FileNotFoundError, ValueError) as error:
            print(f'skip {folder}: {error}')
            continue
        if len(run[0]) < 10:
            print(f'skip {folder}: only {len(run[0])} steps')
            continue
        runs.append(folder)
        lengths.append(len(run[0]))     # Images are read again per run: 83 runs at once need > 11 GB (OOM, 12-15).
        del run
    if not runs:
        raise SystemExit('No usable runs')
    max_len = max(lengths)
    split = args.out / args.split
    split.mkdir(parents=True, exist_ok=True)
    (args.out / 'sheets').mkdir(exist_ok=True)
    shape = (len(runs), max_len)
    # A killed run must not leave old metadata next to new, still empty masks.
    for name in ('episodes.csv', 'episode_end.npy', 'robot_states.npy'):
        (split / name).unlink(missing_ok=True)
    images_out = np.lib.format.open_memmap(split / 'camera_right.npy', 'w+', np.uint8, (*shape, *SMALL[::-1], 3))
    states_out = np.zeros((*shape, 216), np.float32)
    packed = {name: np.lib.format.open_memmap(split / f'camera_right_{name}.packbits.npy', 'w+', np.uint8,
                                               (*shape, SMALL[1], (SMALL[0] + 7) // 8))
              for name in ('sock', 'foot', 'robot', 'gripper')}
    for array in packed.values():
        array[:] = 0

    raw = ROOT / 'dataset/raw_data' / args.dataset_key
    refs = [(s, n, a, b, raw / s / n) for s, n, a, b in G.episodes(args.dataset_key)]
    refs = [e for e in refs if G.has_masks(e[4], e[2], e[3])]
    ref_thumbs = {e[1]: G.thumb(e[4], e[2]) for e in refs}
    spec = R.load_prompts(args.prompts)
    predictor = G.build_predictor(args.sam2_root.resolve(), args.sam2_config,
                                  args.sam2_checkpoint or args.sam2_root / 'checkpoints/sam2_hiera_small.pt', args.device)
    rows = []
    for k, folder in enumerate(runs):
        steps, images, states = load_run(folder)
        count = len(steps)
        frames = Frames(images)
        scene, ref, score = sock_foot(predictor, frames, count, refs, ref_thumbs, args.ref_candidates, args.threshold)
        robot_masks, gripper_masks = robot(predictor, frames, count, spec, scene, args.threshold)
        images_out[k, :count] = images
        states_out[k, :count] = states
        small = {'sock': scene['sock'], 'foot': scene['foot'], 'robot': robot_masks, 'gripper': gripper_masks}
        for name, masks in small.items():
            packed[name][k, :count] = np.packbits(np.stack(masks), axis=-1)
        picks = np.linspace(0, count - 1, 8).astype(int)
        tiles = [overlay(images[t], {n: small[n][t] for n in small}, steps[t]) for t in picks]
        cv2.imwrite(str(args.out / 'sheets' / f'{folder.name}.jpg'),
                    np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        meta = json.loads((folder / 'run.json').read_text()) if (folder / 'run.json').is_file() else {}
        row = {'episode': folder.name, 'steps': count, 'ckpt': meta.get('ckpt_path', ''),
               'execute': meta.get('execute', ''), 'sock_reference': ref, 'reference_iou': round(score, 3),
               'empty_gripper_frames': int(sum(not m.any() for m in gripper_masks)),
               'empty_sock_frames': int(sum(not m.any() for m in scene['sock']))}
        rows.append(row)
        print(f'[{k + 1}/{len(runs)}]', row, flush=True)
    images_out.flush()
    for array in packed.values():
        array.flush()
    np.save(split / 'robot_states.npy', states_out)
    np.save(split / 'episode_end.npy', np.cumsum([r['steps'] for r in rows]))
    with (split / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {split} ({len(rows)} runs) and {args.out / "sheets"}')


if __name__ == '__main__':
    main()
