"""Video check of tactile labels: frames 0.5 s after the close for robot misses (natural, staged), robot successes and human miss -> regrasp pairs.
Staged runs also show frame 10 (start) to see the sock being moved. -> out/check_frames.png"""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
rob, reg = pd.read_csv(HERE / 'out/robot_closes.csv'), pd.read_csv(HERE / 'out/human_regrasps.csv')
def real(run, t): return np.asarray(cv2.imread(str(ROOT / 'output/online' / f'eval_{run}' / 'inputs' / f'{t:06d}.png'))[..., ::-1])
def demo(sp, ep, t):
    import csv; names = [e['episode'] for e in csv.DictReader((DATA / sp / 'episodes.csv').open())]
    return np.array(np.load(DATA / sp / 'camera_right.npy', mmap_mode='r')[names.index(ep), t])
cl = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv'); cl = cl[cl.n == 1]
tiles = []
def add(im, text):
    im = np.ascontiguousarray(im.copy()); cv2.rectangle(im, (0, 0), (319, 16), (0, 0, 0), -1); cv2.putText(im, text[:52], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1); tiles.append(im)
first = rob[rob.n == 1].merge(cl[['run', 'side', 'close']], on=['run', 'side'])
for _, r in first[(first.kind == 'natural') & (first.label == 'empty')].iterrows(): add(real(r.run, int(r.close) + 5), f'NATURAL miss {r.side} {r.run[-14:]} +0.5s')
for _, r in first[(first.kind == 'staged') & (first.label == 'empty')].sample(4, random_state=0).iterrows():
    add(real(r.run, 10), f'staged {r.side} {r.run[-16:]} start'); add(real(r.run, int(r.close) + 5), f'staged miss {r.side} +0.5s')
for _, r in first[(first.kind == 'natural') & (first.label == 'grasp')].sample(2, random_state=0).iterrows(): add(real(r.run, int(r.close) + 5), f'natural grasp {r.side} {r.run[-14:]}')
for _, r in reg[reg.in_regrasp_set].drop_duplicates('ep').sample(3, random_state=0).iterrows():
    add(demo(r.split, r.ep, int(r.miss) + 5), f'human miss {r.side} {r.ep[11:19]} ({r.label})'); add(demo(r.split, r.ep, int(r.success) + 5), f'human regrasp {r.side} success')
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(HERE / 'out/check_frames.png'), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])[..., ::-1]); print(len(tiles), 'tiles')
