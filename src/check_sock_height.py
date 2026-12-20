#!/usr/bin/env python3
"""Check, before a real run, how high the garment opening starts in the image compared with the demos.

opening y = centroid of the sock-foot contact zone (geometry_target.py) in the 320 x 240 model input, in px.
Smaller = further from the robot = sock pulled on further (demos: about 59 px at 5 cm, 23 px at 15 cm).
Same SAM 2 masks as prepare_online_eval.py, so the values match the offline analysis.
Nothing is sent to the robot.

  python3 src/check_sock_height.py --pos 5                                   # live camera (ROS), Ctrl-C to stop
  python3 src/check_sock_height.py --pos 5 --once                            # one measurement
  python  src/check_sock_height.py --runs output/online/eval_ss16k*          # recorded runs (pos from the name)
  python  src/check_sock_height.py --pos 5 --image head.png                  # camera image or 320 x 240 input

Verdict: OK = within --tol px of the demo mean; RANGE = inside the demo min..max of that position;
NG = outside. Overlays (green line: demo mean, grey: demo min/max, yellow: measured) go to --out.
Exit code with --once / --image / --runs: 1 if any measurement is NG or failed.
"""
import argparse
import csv
import glob
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from geometry_target import geometry_target

ROOT = Path(__file__).resolve().parents[1]
SIZE = (320, 240)
DEMO_SPLITS = ('train', 'test', 'eval')


def opening_xy(sock, foot):
    """(x, y) px of the opening in 320 x 240 masks, or None."""
    target, valid = geometry_target(sock, foot, np.zeros_like(sock))
    return (float(target[2]) * SIZE[0] / 10, float(target[3]) * SIZE[1] / 10) if valid[2] else None


def demo_reference(dataset_dir):
    """{pos cm: (mean, min, max)} of the opening y at the first frame of every demo."""
    values = {}
    for split in DEMO_SPLITS:
        d = Path(dataset_dir) / split
        if not (d / 'episodes.csv').is_file():
            continue
        sock, foot = (np.load(d / f'camera_right_{k}.packbits.npy', mmap_mode='r') for k in ('sock', 'foot'))
        with (d / 'episodes.csv').open() as stream:
            names = [row['episode'] for row in csv.DictReader(stream)]
        for i, name in enumerate(names):
            masks = [np.unpackbits(np.asarray(m[i, 0]), axis=-1)[:, :SIZE[0]].astype(bool) for m in (sock, foot)]
            point = opening_xy(*masks)
            if point:
                values.setdefault(position(name), []).append(point[1])
    if not values:
        raise SystemExit(f'No demo masks in {dataset_dir}')
    return {p: (float(np.mean(v)), min(v), max(v)) for p, v in sorted(values.items())}


def position(name):
    match = re.search(r'_([0-9.]+)cm', name)
    return float(match.group(1)) if match else None


def equivalent_cm(y, reference):
    """Demo position with the same mean opening y (linear between positions), as text."""
    cm = sorted(reference)
    means = [reference[p][0] for p in cm]
    if y > max(means):
        return f'{cm[0]:g}cm より手前'
    if y < min(means):
        return f'{cm[-1]:g}cm より奥'
    return f'約 {np.interp(-y, [-m for m in means], cm):.1f}cm'


def judge(y, pos, reference, tol):
    """(verdict, message) for an opening y (px) at the nominal position pos (cm)."""
    mean, low, high = reference[pos]
    diff = y - mean
    verdict = 'OK' if abs(diff) <= tol else 'RANGE' if low <= y <= high else 'NG'
    text = f'y={y:.1f}px  デモ {pos:g}cm: {mean:.1f} ({low:.1f}〜{high:.1f})  差 {diff:+.1f}px  デモ換算 {equivalent_cm(y, reference)}'
    if verdict != 'OK':
        text += f'  → はき口を{"手前(ロボット側)" if diff < 0 else "奥(すね側)"}へ {abs(diff):.0f}px'
    return verdict, text


class Meter:
    """Opening position of one RGB image, with the SAM 2 prompts of the most similar masked demo start frames."""

    def __init__(self, args):
        import generate_sock_masks as G
        import prepare_online_eval as P
        self.P, self.args = P, args
        raw = ROOT / 'dataset/raw_data' / args.dataset_key
        self.refs = [(s, n, a, b, raw / s / n) for s, n, a, b in G.episodes(args.dataset_key)]
        self.refs = [e for e in self.refs if G.has_masks(e[4], e[2], e[3])]
        if not self.refs:
            raise SystemExit(f'No masked reference episodes in {raw}')
        self.thumbs = {e[1]: G.thumb(e[4], e[2]) for e in self.refs}
        self.predictor = G.build_predictor(args.sam2_root.resolve(), args.sam2_config,
                                           args.sam2_root.resolve() / 'checkpoints/sam2_hiera_small.pt', args.device)

    def __call__(self, rgb):
        """(320 x 240 RGB, sock mask, foot mask, opening (x, y) or None, reference IoU)"""
        small = np.asarray(Image.fromarray(rgb).resize(SIZE, Image.BILINEAR))   # as the controller does
        scene, _, score = self.P.sock_foot(self.predictor, self.P.Frames(small[None]), 1, self.refs, self.thumbs,
                                           self.args.ref_candidates, self.args.threshold)
        sock, foot = scene['sock'][0], scene['foot'][0]
        return small, sock, foot, opening_xy(sock, foot), score


def draw(small, sock, foot, point, reference, pos, verdict, scale=3):
    view = small.copy()
    view[sock], view[foot] = (255, 0, 0), (0, 200, 0)
    view = cv2.cvtColor(cv2.addWeighted(small, 0.65, view, 0.35, 0), cv2.COLOR_RGB2BGR)
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    mean, low, high = reference[pos]
    for y, color, width in ((low, (170, 170, 170), 1), (high, (170, 170, 170), 1), (mean, (0, 255, 0), 2)):
        cv2.line(view, (0, round(y * scale)), (view.shape[1], round(y * scale)), color, width)
    label = f'{pos:g}cm demo {mean:.1f}'
    if point:
        x, y = (round(v * scale) for v in point)
        cv2.line(view, (x - 90, y), (x + 90, y), (0, 255, 255), 2)
        label += f'  now {point[1]:.1f}'
    cv2.putText(view, f'{label}  {verdict}', (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return view


def measure(meter, rgb, pos, reference, args, name):
    small, sock, foot, point, score = meter(rgb)
    if point is None:
        verdict, text = 'FAIL', '靴下と足の境目が見つかりません(マスクを確認)'
    else:
        verdict, text = judge(point[1], pos, reference, args.tol)
    warning = f'  [注意: 参照マスクとの一致が低い IoU={score:.2f}。画像を確認]' if score < args.min_iou else ''
    print(f'[{verdict}] {name}  {text}{warning}', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / f'{name}.jpg'), draw(small, sock, foot, point, reference, pos, verdict))
    return verdict


def live(meter, reference, args):
    import rospy
    from sensor_msgs.msg import Image as RosImage
    from rt_control_ACT_xela import CAMERA_TOPIC, camera_rgb

    import os
    import socket
    import rosgraph
    uri = os.environ.get('ROS_MASTER_URI', 'http://localhost:11311')
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(3.0)
    try:    # init_node would otherwise retry forever without saying why
        rosgraph.Master('/check_sock_height').getPid()
    except Exception as error:
        raise SystemExit(f'ROS マスター {uri} に接続できません ({error})。\n'
                         'ロボット側で roscore / 制御が起動しているか、ROS_MASTER_URI と ping を確認してください。\n'
                         '保存した画像なら --image で測れます。')
    finally:
        socket.setdefaulttimeout(previous)
    rospy.init_node('check_sock_height', anonymous=True, disable_signals=True)
    verdict = 'FAIL'
    while True:
        try:    # A new subscription per measurement: never an old, queued frame.
            msg = rospy.wait_for_message(CAMERA_TOPIC, RosImage, timeout=args.timeout)
        except rospy.ROSException:
            raise SystemExit(f'{CAMERA_TOPIC}: {args.timeout:g} 秒以内に画像が来ません')
        verdict = measure(meter, camera_rgb(msg), args.pos, reference, args, f'live_{args.pos:g}cm')
        if args.once:
            return [verdict]
        time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pos', type=float, help='Nominal sock position in cm (--runs: default from the run name)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--image', type=Path, nargs='+', help='Saved images instead of the live camera')
    source.add_argument('--runs', nargs='+', help='Run folders or globs: uses the first image in inputs/')
    parser.add_argument('--once', action='store_true', help='Live: measure once and exit')
    parser.add_argument('--interval', type=float, default=1.0, help='Live: pause between measurements (s)')
    parser.add_argument('--timeout', type=float, default=5.0, help='Live: wait for a camera frame (s)')
    parser.add_argument('--tol', type=float, default=3.0, help='OK within this distance of the demo mean (px)')
    parser.add_argument('--min-iou', type=float, default=0.5, help='Warn below this overlap with the reference masks')
    parser.add_argument('--out', type=Path, default=ROOT / 'output/sock_height')
    parser.add_argument('--dataset_dir', type=Path, default=ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
    parser.add_argument('--dataset-key', default='sock_regrasping_dataset_v4')
    parser.add_argument('--sam2-root', type=Path, default=ROOT.parents[1] / 'ShareSet/sam2_realtime')
    parser.add_argument('--sam2-config', default='sam2_hiera_s.yaml')
    parser.add_argument('--threshold', type=float, default=0.2)
    parser.add_argument('--ref-candidates', type=int, default=5)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.pos is None and not args.runs:
        parser.error('--pos is required')
    reference = demo_reference(args.dataset_dir)
    if args.pos is not None and args.pos not in reference:
        parser.error(f'--pos must be one of {", ".join(f"{p:g}" for p in reference)}')

    items = []
    for path in args.image or []:
        items.append((path, args.pos, path.stem))
    for folder in sorted({Path(f) for pattern in args.runs or [] for f in glob.glob(pattern)}):
        pos = args.pos if args.pos is not None else position(folder.name)
        images = sorted((folder / 'inputs').glob('*.png'))
        if pos not in reference or not images:
            print(f'skip {folder}: no inputs/*.png or no known _<pos>cm in the name')
            continue
        items.append((images[0], pos, folder.name))
    if (args.image or args.runs) and not items:
        raise SystemExit('No usable images')

    meter = Meter(args)
    if items:
        verdicts = [measure(meter, np.asarray(Image.open(path).convert('RGB')), pos, reference, args, name)
                    for path, pos, name in items]
    else:
        verdicts = live(meter, reference, args)
    print(f'画像: {args.out}')
    return int(any(v in ('NG', 'FAIL') for v in verdicts))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
