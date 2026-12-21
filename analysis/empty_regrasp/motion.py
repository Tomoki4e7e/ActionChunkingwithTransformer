"""Between consecutive closes after an empty close (r2 runs): largest excursion of the arm from the close pose while open, command
excursion, and distance of the next close from the first one. Also a contact sheet of the input images at the closes."""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / 'closes.csv', keep_default_na=False, na_values=[''])
ARM = {'L': slice(0, 7), 'R': slice(9, 16)}; W = {'L': 7, 'R': 16}
rms = lambda x: np.rad2deg(np.sqrt((x ** 2).mean(-1)))
rows, tiles = [], []
for (run, side), g in d[d.run.str.contains('kr')].groupby(['run', 'side']):
    if g[(g.n == 1)].label.iloc[0] != 'empty' and not (run.endswith('15cm_01') and side == 'R'): continue
    f = ROOT / 'output/online' / f'eval_{run}'
    X = pd.read_csv(f / 'inference.csv', usecols=[f'observed_{i}' for i in range(216)] + [f'predicted_{i}' for i in range(18)])
    S, P = X[[f'observed_{i}' for i in range(18)]].to_numpy(), X[[f'predicted_{i}' for i in range(18)]].to_numpy(); a = ARM[side]
    c = g.close.tolist()
    for i in range(len(c) - 1):
        o = c[i] + g.held.iloc[i]
        rows.append(dict(run=run, side=side, n=i + 1, label=g.label.iloc[i], open_steps=c[i + 1] - o, excursion=rms(S[c[i]:c[i + 1], a] - S[c[i], a]).max(),
                         cmd_excursion=rms(P[c[i]:c[i + 1], a] - P[c[i], a]).max(), next_close_from_this=rms(S[c[i + 1], a] - S[c[i], a]), next_close_from_first=rms(S[c[i + 1], a] - S[c[0], a])))
    im = [Image.open(f / 'inputs' / f'{t + 3:06d}.png').convert('RGB') for t in (c + c[-1:] * 6)[:6]]
    tiles.append(np.concatenate([np.asarray(x) for x in im], 1)); print(run, side, 'tiles at', (c + c[-1:] * 6)[:6])
r = pd.DataFrame(rows); r.to_csv(HERE / 'motion.csv', index=False, float_format='%.2f')
r['which'] = np.where(r.n == 1, 'first', 'later'); r['opt'] = r.run.str[6:8]
print(r[r.label == 'empty'].groupby(['opt', 'which'])[['open_steps', 'excursion', 'cmd_excursion', 'next_close_from_this', 'next_close_from_first']].agg(['count', 'median', 'max']).round(1).T.to_string())
Image.fromarray(np.concatenate(tiles)).save(HERE / 'closes.png')
f = ROOT / 'output/online/eval_off16kr2bin_missL_10cm_04/inference.csv'
S = pd.read_csv(f, usecols=[f'observed_{i}' for i in range(36, 126)]).to_numpy(); C = S - S[:5].mean(0); u = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')['right_u']
print('10cm_04 R, norm / cos after the 5th close', [(t, int(np.linalg.norm(C[t])), round(float(C[t] @ u / np.linalg.norm(C[t])), 2)) for t in range(365, 600, 30)])
