"""Fit the data needed by the scene-shift augmentation (src/scene_shift.py, docs/rgb_aug_progress.md §7.13).

The augmentation moves the person and the garment in the image by (dx, dy) pixels and changes the arm
targets so that each gripper still grasps the same point of the garment. For that it needs, per arm, how
the joint angles map to the gripper's image position, and which joint change realises a given image
shift. Everything is fitted from the demonstrations; there is no URDF or camera calibration:

  J, b    gripper image centroid (px) = J @ joints (rad) + b, least squares on frames from the start of
          the episode to just after that gripper first closes (the reach), where the gripper is visible.
  K       joint change for an image shift: dq = K @ (dx, dy), K = S J^T (J S J^T)^-1 with S the covariance
          of the arm's joints at the moment it closes, over the train episodes. This is the smallest change
          in the metric of the demonstrated grasp configurations, so the arm moves the way it does between
          demonstrations (including the depth direction the image does not show), and J @ K = I.
  static  the robot's own body, which never moves in a head camera: robot pixels seen in >= 40 % of the
          frames, connected to the bottom centre of the image, holes filled. The rest of the robot mask is
          the two arms. body_plate: mean colour of each body pixel over the frames where it is visible,
          used for body pixels that the moved garment uncovers.

It also prints the checks and the measured spread of the garment placement used to size the shift:

  * fit quality (R^2 on train and test frames) for both pairings of arm <-> image side;
  * K against the demonstrations: the 5 -> 15 cm change of each arm's grasp configuration, against what K
    gives for the image displacement of that gripper (cosine, size);
  * the opening position at t = 0: spread within one nominal position in the demonstrations and the offset
    of the real-robot runs (dataset/online_eval) from the demonstrations at the same nominal position.

  python src/scene_shift_fit.py --out dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz
"""
import argparse
import csv
import os
import re

import cv2
import numpy as np

from geometry_target import geometry_target, gripper_centroids

ARMS = {'left': (slice(0, 7), 7), 'right': (slice(9, 16), 16)}   # joint slice, gripper width index
SIDES = {'left': 0, 'right': 1}                                   # index in gripper_centroids()
CLOSE_THRESHOLD = 0.035      # gripper width (m) below which a gripper counts as closed (as the eval scripts)
STATIC_FRACTION = 0.4    # robot pixels seen this often (connected to the bottom centre) = the robot's body
STATIC_MARGIN = 2


def unpack(packed, width):
    return np.unpackbits(np.asarray(packed), axis=-1)[:, :width].astype(bool)


def first_close(widths, threshold=CLOSE_THRESHOLD, start=0):
    closed = np.nonzero(np.asarray(widths[start:]) < threshold)[0]
    return int(closed[0]) + start if len(closed) else None


def load_split(split_dir):
    data = {'states': np.load(os.path.join(split_dir, 'robot_states.npy'), mmap_mode='r'),
            'names': [row['episode'] for row in csv.DictReader(open(os.path.join(split_dir, 'episodes.csv')))]}
    ends = os.path.join(split_dir, 'episode_end.npy')
    data['lengths'] = (np.diff(np.load(ends).astype(np.int64), prepend=0) if os.path.isfile(ends)
                       else np.full(len(data['names']), data['states'].shape[1]))
    for key, suffix in (('sock', 'sock'), ('foot', 'foot'), ('gripper', 'gripper'), ('robot', 'robot')):
        path = os.path.join(split_dir, f'camera_right_{suffix}.packbits.npy')
        data[key] = np.load(path, mmap_mode='r') if os.path.isfile(path) else None
    return data


def position(name):
    match = re.search(r'_([\d.]+)cm', name)
    return float(match.group(1)) if match else np.nan


def reach_samples(data, width, step=2, after_close=10):
    """Per arm and image side: (joints, centroid) pairs on reach frames where that side's gripper is visible."""
    out = {(arm, side): ([], []) for arm in ARMS for side in SIDES}
    for i, length in enumerate(data['lengths']):
        states = np.asarray(data['states'][i, :length])
        closes = {arm: first_close(states[:, grip]) for arm, (_, grip) in ARMS.items()}
        last = max((c for c in closes.values() if c is not None), default=None)
        if last is None:
            continue
        for t in range(0, min(last + after_close, length), step):
            centroids = gripper_centroids(unpack(data['gripper'][i, t], width))
            for arm, (joints, _) in ARMS.items():
                if closes[arm] is None or t > closes[arm] + after_close:
                    continue
                for side, index in SIDES.items():
                    if centroids[index] is not None:
                        out[arm, side][0].append(states[t, joints])
                        out[arm, side][1].append(centroids[index])
    return {key: (np.array(q), np.array(p)) for key, (q, p) in out.items()}


def fit_linear(q, p):
    design = np.c_[q, np.ones(len(q))]
    coef, *_ = np.linalg.lstsq(design, p, rcond=None)
    return coef[:-1].T, coef[-1]          # J (2, 7), b (2,)


def r2(J, b, q, p):
    residual = p - (q @ J.T + b)
    return 1 - residual.var(axis=0) / p.var(axis=0)


def grasp_records(data, width):
    """Per episode and arm: joints at the first close and the opening position (px) at that frame."""
    records = []
    for i, length in enumerate(data['lengths']):
        states = np.asarray(data['states'][i, :length])
        for arm, (joints, grip) in ARMS.items():
            t = first_close(states[:, grip])
            if t is None:
                continue
            target, valid = geometry_target(unpack(data['sock'][i, t], width), unpack(data['foot'][i, t], width),
                                            unpack(data['gripper'][i, t], width))
            if not valid[2]:
                continue
            records.append(dict(arm=arm, pos=position(data['names'][i]), q=states[t, joints],
                                opening=np.array([target[2] * width / 10, target[3] * data['sock'].shape[2] / 10])))
    return records


def opening_at_start(data, width, frames=(0, 5, 10)):
    rows = []
    for i, name in enumerate(data['names']):
        points = []
        for t in frames:
            if t >= data['lengths'][i]:
                continue
            target, valid = geometry_target(unpack(data['sock'][i, t], width), unpack(data['foot'][i, t], width),
                                            unpack(data['gripper'][i, t], width))
            if valid[2]:
                points.append([target[2] * width / 10, target[3] * data['sock'].shape[2] / 10])
        if points:
            rows.append((position(name), np.mean(points, axis=0)))
    return rows


def static_robot(data, width, step=10, fraction=STATIC_FRACTION, margin=STATIC_MARGIN):
    """The robot's own body in a head camera: the robot-mask region seen in >= `fraction` of the frames that
    is connected to the bottom centre of the image (where the body enters), with holes filled (parts hidden
    behind the garment or an arm in some frames) and widened by `margin` px (mask edges)."""
    count, total = None, 0
    for i, length in enumerate(data['lengths']):
        for t in range(0, length, step):
            mask = unpack(data['robot'][i, t], width)
            count = mask.astype(np.int32) if count is None else count + mask
            total += 1
    frequent = (count >= fraction * total).astype(np.uint8)
    height = frequent.shape[0]
    _, labels = cv2.connectedComponents(frequent)
    bottom = labels[height - 1, width // 2]
    if bottom == 0:
        raise ValueError('robot mask is not present at the bottom centre of the image; cannot find the body')
    body = (labels == bottom).astype(np.uint8)
    outside = body.copy()
    flood = np.zeros((height + 2, width + 2), np.uint8)
    cv2.floodFill(outside, flood, (0, 0), 2)           # background reachable from the corner
    body = outside != 2
    kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
    return cv2.dilate(body.astype(np.uint8), kernel) > 0


def body_plate(split_dir, data, width, step=20):
    """Mean colour of each pixel over the frames where the robot mask covers it: what the robot's body looks
    like where the garment or a moved arm hid it (used to fill uncovered body pixels)."""
    images = np.load(os.path.join(split_dir, 'camera_right.npy'), mmap_mode='r')
    total = np.zeros(images.shape[2:], np.float64)
    count = np.zeros(images.shape[2:4], np.float64)
    for i, length in enumerate(data['lengths']):
        for t in range(0, length, step):
            mask = unpack(data['robot'][i, t], width)
            total[mask] += images[i, t][mask]
            count += mask
    plate = total / np.maximum(count, 1)[..., None]
    return np.clip(plate, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset_dir', default='dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    parser.add_argument('--real_dir', default='dataset/online_eval/v4_rgb/online',
                        help='Prepared real-robot runs (prepare_online_eval.py) for the placement offset; optional.')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    train = load_split(os.path.join(args.dataset_dir, 'train'))
    test = load_split(os.path.join(args.dataset_dir, 'test'))
    height, width = np.load(os.path.join(args.dataset_dir, 'train', 'camera_right.npy'), mmap_mode='r').shape[2:4]

    # 1. Joints -> image position, and which image side each arm is.
    fit_train, fit_test = reach_samples(train, width), reach_samples(test, width)
    print('gripper image position ~ joints (R^2 x, y)   train | test')
    for arm in ARMS:
        for side in SIDES:
            q, p = fit_train[arm, side]
            if len(q) < 50:
                print(f'  {arm:5s} arm vs image-{side:5s}: {len(q)} frames')
                continue
            J, b = fit_linear(q, p)
            qt, pt = fit_test[arm, side]
            print(f'  {arm:5s} arm vs image-{side:5s}: {np.round(r2(J, b, q, p), 2)} | '
                  f'{np.round(r2(J, b, qt, pt), 2) if len(qt) > 20 else "-"}   ({len(q)} frames)')

    result = {}
    records = grasp_records(train, width)
    print('\nK = S J^T (J S J^T)^-1 checks')
    for arm, (joints, _) in ARMS.items():
        q, p = fit_train[arm, arm]
        J, b = fit_linear(q, p)
        grasps = [r for r in records if r['arm'] == arm]
        Q = np.array([r['q'] for r in grasps])
        O = np.array([r['opening'] for r in grasps])
        S = np.cov(Q.T)
        K = S @ J.T @ np.linalg.inv(J @ S @ J.T)
        result.update({f'J_{arm}': J, f'b_{arm}': b, f'K_{arm}': K})
        # Validation: between demonstrations at 5 and 15 cm the gripper moves in the image by J @ dq. Does K,
        # given only that image displacement, recover the demonstrated joint change dq (direction and size)?
        # (The grasp point itself is not a fixed offset from the opening across positions, since the garment
        # deforms; the augmentation only uses rigid shifts, so it is the image -> joint step that matters.)
        pos = np.array([r['pos'] for r in grasps])
        dq = Q[pos == 15].mean(0) - Q[pos == 5].mean(0)
        dp = J @ dq
        dq_hat = K @ dp
        cosine = dq @ dq_hat / np.linalg.norm(dq) / np.linalg.norm(dq_hat)
        print(f'  {arm}: 5->15 cm the gripper moves {np.round(dp, 1)} px (opening {np.round(O[pos == 15].mean(0) - O[pos == 5].mean(0), 1)}); '
              f'grasp change {np.linalg.norm(np.degrees(dq)):.1f} deg, K from the image move '
              f'{np.linalg.norm(np.degrees(dq_hat)):.1f} deg, cosine {cosine:.2f}; J @ K = {np.round(J @ K, 3).tolist()}')
        print(f'         per 10 px: dx -> {np.round(np.degrees(K[:, 0] * 10), 1)} deg, '
              f'dy -> {np.round(np.degrees(K[:, 1] * 10), 1)} deg')

    # 2. Placement spread: opening at the start of each episode.
    demo = opening_at_start(train, width)
    print('\nopening at t=0 (px): demo mean / sd within a nominal position; real - demo')
    real = []
    if args.real_dir and os.path.isfile(os.path.join(args.real_dir, 'episodes.csv')):
        real = opening_at_start(load_split(args.real_dir), width)
    offsets, spreads = [], []
    for pos in sorted({p for p, _ in demo}):
        d = np.array([o for p, o in demo if p == pos])
        r = np.array([o for p, o in real if p == pos])
        spreads.append(d.std(0))
        line = f'  {pos:5.1f} cm: demo {np.round(d.mean(0), 1)} sd {np.round(d.std(0), 1)} (n={len(d)})'
        if len(r):
            offsets.append(np.abs(r.mean(0) - d.mean(0)) + r.std(0))
            line += f'   real - demo {np.round(r.mean(0) - d.mean(0), 1)} sd {np.round(r.std(0), 1)} (n={len(r)})'
        print(line)
    spread = np.max(spreads, axis=0)
    reach = np.max(offsets, axis=0) if offsets else 3 * spread
    print(f'  largest |real - demo| + sd: {np.round(reach, 1)} px; largest demo sd: {np.round(spread, 1)} px')
    print(f'  suggested: --scene_shift dx={reach[0]:.0f},dy={reach[1]:.0f}  (covers the measured real placement; '
          'symmetric, so it does not encode the direction of this setup)')

    result['static_robot'] = static_robot(train, width)
    result['body_plate'] = body_plate(os.path.join(args.dataset_dir, 'train'), train, width)
    result['image_shape'] = np.array([height, width])
    result['close_threshold'] = np.array(CLOSE_THRESHOLD)
    result['suggested_shift'] = reach
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **result)
    print(f'\nstatic robot pixels: {int(result["static_robot"].sum())}; saved {args.out}')


if __name__ == '__main__':
    main()
