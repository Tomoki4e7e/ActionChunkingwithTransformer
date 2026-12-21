"""Every close of each gripper in the OFF16K runs without (bin) / with (r1, r2) the reopening option: what it holds, whether it
reopens, how far the arm moved between consecutive closes, and what the next close holds.
Label at +8..+22 (or up to the reopening, at least 5 frames): contact_label of src/reach_set_eval.py.
  python analysis/empty_regrasp/count.py -> closes.csv
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'src'))
from reach_set_eval import contact_label
PAT = np.load(ROOT / 'log/tactile_empty_pattern/both.npz')
SIDES = {'L': (slice(126, 216), 7, 'left', slice(0, 7)), 'R': (slice(36, 126), 16, 'right', slice(9, 16))}
rows = []
for run in sorted(glob.glob(str(ROOT / 'output/online/eval_off16k*'))):
    run = Path(run); meta = json.loads((run / 'run.json').read_text())
    S = pd.read_csv(run / 'inference.csv', usecols=[f'observed_{i}' for i in range(216)]).to_numpy()
    for s, (tac, w, key, arm) in SIDES.items():
        C = S[:, tac] - S[:5, tac].mean(0); t, prev, n = 1, None, 0
        while t < len(S):
            if S[t, w] < .010 and S[t - 1, w] >= .010:
                op = np.flatnonzero(S[t:, w] > .035); end = t + int(op[0]) if len(op) else len(S)
                stop = min(end - 3, t + 22); start = min(t + 8, stop - 5)
                lab = contact_label(C[start:stop].mean(0), PAT[f'{key}_u']) if stop - start >= 5 and start > t else 'short'
                n += 1
                rows.append(dict(run=run.name[5:], fade=meta.get('gripper_agg_fade'), weight=meta.get('gripper_agg_weight'), side=s, n=n, close=t, label=lab,
                                 held=end - t, reopened=bool(len(op)), T=len(S),
                                 moved=np.rad2deg(np.sqrt(((S[t, arm] - S[prev, arm]) ** 2).mean())) if prev else np.nan))
                prev, t = t, end
            t += 1
d = pd.DataFrame(rows); d.to_csv(ROOT / 'analysis/empty_regrasp/closes.csv', index=False, float_format='%.2f')
d['opt'] = np.where(d.weight.isna(), 'none', np.where(d.run.str.contains('r2'), 'r2', np.where(d.run.str.contains('r1'), 'r1', 'g1')))
pd.set_option('display.width', 200, 'display.max_rows', 300)
print(d[d.opt.isin(['r1', 'r2'])].drop(columns=['weight', 'fade']).round(1).to_string())
for (o, s), g in d.groupby(['opt', 'side']):
    f = g[(g.n == 1) & g.label.isin(['empty', 'none'])]; ok = 0; opened = 0
    for r in f.itertuples():
        later = g[(g.run == r.run) & (g.n > 1)]; opened += r.reopened and r.held <= 100; ok += (later.label == 'grasp').any()
    print(o, s, 'runs', d[d.opt == o].run.nunique(), 'first close empty/none', len(f), 'reopened<=100', opened, 'later close is a grasp', ok)
