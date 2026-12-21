"""Stages from contact events, causal (usable online), the same rule for both hands, frames of 0.2 s.
A hand HOLDS when it is closed (width < 25 mm) and the contact norm without the empty-close pattern is >= ON for CONFIRM frames;
it stops holding when it opens or the contact is < OFF for CONFIRM frames.
Stage: 0 nothing held yet, 1 one hand holds, 2 both hold (pull / dressing). After 2: `done` (3) for the last loss of the hold (offline label only)."""
import csv
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
ON, OFF, CONFIRM, WIDTH = 1.0, .5, 2, .025       # thousand counts

def load(path):
    z = np.load(path); src, name = Path(path).stem.split('__'); return dict(src=src, name=name, **{k: z[k].astype(np.float32) for k in ('image', 'joint', 'torque', 'touch')}, t=z['t'])

def holds(e, on=ON, off=OFF, confirm=CONFIRM):
    out = np.zeros((len(e['t']), 2), bool)
    for h, (w, c) in enumerate(((7, slice(0, 90)), (16, slice(90, 180)))):
        norm, closed, state, up, down = np.linalg.norm(e['touch'][:, c], axis=1), e['joint'][:, w] < WIDTH, False, 0, 0
        for i in range(len(norm)):
            up = up + 1 if closed[i] and norm[i] >= on else 0; down = down + 1 if norm[i] < off else 0
            if not state and up >= confirm: state = True
            elif state and (not closed[i] or down >= confirm): state = False
            out[i, h] = state
    return out

def stages(e, **k):
    h = holds(e, **k); n = h.sum(1); s = n.copy(); two = np.flatnonzero(n == 2)
    if len(two): s[two[-1] + 1:] = 3
    return s, h

def sequence(s):
    return ''.join(str(x) for x in s[np.r_[True, np.diff(s) != 0]])

def closes(e):
    out = []
    for h, w in enumerate((7, 16)):
        x = e['joint'][:, w] < WIDTH; c = np.flatnonzero(x[1:] & ~x[:-1]) + 1
        for q in c:
            o = np.flatnonzero(~x[q:]); out.append((h, int(q), q + int(o[0]) if len(o) else len(x)))
    return out

def multi(e): return max(np.bincount([h for h, _, _ in closes(e)], minlength=2)) > 1

if __name__ == '__main__':
    import collections, sys
    E = [load(p) for p in sorted((HERE / 'feat').glob('*.npz'))]
    for kind in ('train', 'eval', 'test', 'real'):
        G = [e for e in E if e['src'].endswith(kind)]
        for m in (False, True):
            g = [e for e in G if multi(e) == m]
            if g: print(kind, 'several closes' if m else 'one close per hand', len(g), collections.Counter(sequence(stages(e)[0]) for e in g).most_common(12))
    one = [e for e in E if e['src'].startswith('demo') and not multi(e)]
    for on in (.5, 1., 1.5, 2.5): print('ON', on, 'expected 0123:', np.mean([sequence(stages(e, on=on, off=on / 2)[0]) in ('0123', '012') for e in one]).round(3))
    print('delay hold - close (s)', np.quantile([.2 * (np.flatnonzero(holds(e)[c:, h])[0]) for e in one for h, c, o in closes(e) if holds(e)[c:, h].any()], [.05, .5, .95]))
    odd = [e for e in one if sequence(stages(e)[0]) not in ('0123', '012')]
    for e in odd[:12]: print(e['src'], e['name'], sequence(stages(e)[0]), 'T', len(e['t']))
    # spot check: 0.8 s after closes on the robot, called hold (top) and not hold (bottom)
    from PIL import Image
    rows = {True: [], False: []}
    for e in E:
        if e['src'] != 'real': continue
        h_ = holds(e)
        for h in (0, 1):
            c = [x for x in closes(e) if x[0] == h][:1]
            if c and c[0][2] - c[0][1] > 5: rows[bool(h_[c[0][1] + 4, h])].append((e['name'], h, int(e['t'][min(c[0][1] + 15, c[0][2] - 1)])))
    print({k: len(v) for k, v in rows.items()}); sheet = []
    for k in (True, False):
        pick = [rows[k][i] for i in np.linspace(0, len(rows[k]) - 1, 12).astype(int)]; print(k, [(n[9:], 'LR'[h], t) for n, h, t in pick])
        im = []
        for n, h, t in pick:
            x = np.asarray(Image.open(ROOT / 'output/online' / n / 'inputs' / f'{t:06d}.png').convert('RGB'))[:110, 60:250]; im.append(np.pad(x, ((2, 2), (2, 2), (0, 0)), constant_values=255))
        sheet += [np.concatenate(im[:6], 1), np.concatenate(im[6:], 1)]
    Image.fromarray(np.concatenate(sheet)).resize((sheet[0].shape[1] * 3 // 2, sum(s.shape[0] for s in sheet) * 3 // 2)).save(HERE / 'spotcheck.png')
