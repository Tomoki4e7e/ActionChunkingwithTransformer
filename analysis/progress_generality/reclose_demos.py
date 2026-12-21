"""Demonstrations in which a gripper closes more than once: what the earlier close held and how far the hand moved before the next."""
import csv, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'src')]
from reach_set_eval import contact_label
D = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; P = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
SIDE = {'L': (slice(126, 216), 7, 'left', slice(0, 7)), 'R': (slice(36, 126), 16, 'right', slice(9, 16))}
for sp in ('train', 'eval', 'test'):
    st = np.load(D / sp / 'robot_states.npy', mmap_mode='r'); L = np.diff(np.load(D / sp / 'episode_end.npy'), prepend=0)
    for i, e in enumerate(csv.DictReader((D / sp / 'episodes.csv').open())):
        S = np.asarray(st[i, :L[i]], np.float64)
        for s, (tac, w, key, a) in SIDE.items():
            x = S[:, w] < .025; c = np.flatnonzero(x[1:] & ~x[:-1]) + 1
            if len(c) < 2: continue
            C = S[:, tac] - S[:5, tac].mean(0); out = []
            for j, k in enumerate(c):
                o = np.flatnonzero(~x[k:]); end = k + int(o[0]) if len(o) else len(S); w0, w1 = min(k + 8, end - 1), min(k + 23, end)
                move = '' if j == 0 else f' moved {np.rad2deg(np.sqrt(((S[k, a] - S[c[j-1], a]) ** 2).mean())):.1f}deg'
                out.append(f'[{k}-{end} {contact_label(C[w0:max(w1, w0 + 1)].mean(0), P[key + "_u"])} minw {1000 * S[k:end, w].min():.0f}mm{move}]')
            print(sp, e['episode'][-22:], s, 'T', len(S), ' '.join(out))
