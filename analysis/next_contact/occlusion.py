"""Does the hand hide the target after a miss? Held-out demos (test + eval), camera_right masks of the dataset (sock = garment, gripper).
Frames: 'after a miss' = 0.3 s after the hand reopens following a non-grasp close that is followed by a firm grasp of the same hand;
'ordinary reach' = 1 s before the first firm close of a hand in the other held-out demos.
Per frame: visible garment area (px), share of the garment within 5 px of a gripper (gripper covering / touching it).
-> out/occlusion.csv, out/occlusion_after_miss.png (after-miss frames, gripper red, garment green)"""
import csv, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'analysis/reaim_diagnosis'), str(ROOT / 'src')]
import diagnose as D
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'


def unpack(p, w): return np.unpackbits(p, axis=-1, count=w).astype(bool)


rows, shots = [], []
for sp in ('test', 'eval'):
    d = DATA / sp; img = np.load(d / 'camera_right.npy', mmap_mode='r'); sock = np.load(d / 'camera_right_sock.packbits.npy', mmap_mode='r'); grip = np.load(d / 'camera_right_gripper.packbits.npy', mmap_mode='r')
    names = [e['episode'] for e in csv.DictReader((d / 'episodes.csv').open())]; W = img.shape[3]; k5 = np.ones((11, 11), np.uint8)
    for split, ep, side, T, c in D.demo_regrasps((sp,)):
        i = names.index(ep); picks = []
        for j, (k, end, lab) in enumerate(c):
            if lab != 'grasp' and any(l == 'grasp' for _, _, l in c[j + 1:]) and end + 3 < T: picks.append(('after a miss', end + 3))
        first = next((k for k, _, l in c if l == 'grasp'), None)
        if not any(p[0] == 'after a miss' for p in picks) and first is not None and first >= 10: picks.append(('ordinary reach', first - 10))
        for kind, t in picks:
            s, g = unpack(sock[i, t], W), unpack(grip[i, t], W); near = cv2.dilate(g.astype(np.uint8), k5) > 0
            rows.append(dict(split=sp, ep=ep, side=side, kind=kind, t=t, garment_px=int(s.sum()), share_near_gripper=float((s & near).sum() / max(s.sum(), 1))))
            if kind == 'after a miss' and len(shots) < 12:
                im = np.array(img[i, t]).copy(); im[g] = (.5 * im[g] + [127, 0, 0]).astype(np.uint8); im[s & ~g] = (.6 * im[s & ~g] + [0, 100, 0]).astype(np.uint8)
                cv2.putText(im, f'{ep[11:19]} {side} t{t}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1); shots.append(im)
d = pd.DataFrame(rows); (HERE / 'out').mkdir(exist_ok=True); d.to_csv(HERE / 'out/occlusion.csv', index=False, float_format='%.4g')
print(d.groupby(['kind', 'side']).agg(frames=('t', 'size'), eps=('ep', 'nunique'), garment_px=('garment_px', 'median'), near_gripper=('share_near_gripper', 'median'), hidden_lt_200px=('garment_px', lambda x: int((x < 200).sum()))).round(3).to_string())
if shots:
    while len(shots) % 4: shots.append(np.zeros_like(shots[0]))
    grid = np.vstack([np.hstack(shots[r:r + 4]) for r in range(0, len(shots), 4)]); cv2.imwrite(str(HERE / 'out/occlusion_after_miss.png'), grid[..., ::-1]); print('->', HERE / 'out/occlusion_after_miss.png')
