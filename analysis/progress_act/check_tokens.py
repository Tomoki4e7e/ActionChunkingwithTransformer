"""Token check: ranges, and the un-gated surprise on the recorded closes (10 Hz, weights of src/progress_tokens.py)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/progress_encoder')]
from progress_tokens import DIM, WORK, load_encoder
import evaluate as ev
torch.set_num_threads(2); folder = ROOT / sys.argv[1]; enc = load_encoder(folder); folds = torch.load(folder / 'nets.pt', weights_only=False)['folds']
T, Z = {}, {}
for i, e in enumerate(ev.E): k = f"{e['src']}__{e['name']}"; T[i], Z[i] = enc(dict(np.load(WORK / 'feat' / f'{k}.npz')), folds.get(k))
assert all(np.isfinite(t).all() for t in T.values()); tr = np.concatenate([T[i] for i in T if ev.kind[i] == 'train']); re = np.concatenate([T[i] for i in T if ev.kind[i] == 'real'])
print('left token, train sd', tr.std(0)[:DIM].round(2), '\nmax |train|', np.abs(tr).max(0)[:DIM].round(1), '\nmax |real|', np.abs(re).max(0)[:DIM].round(1))
run = lambda x, n=6: np.min(np.lib.stride_tricks.sliding_window_view(x, n), 1).max() if len(x) >= n else -9.
th = np.quantile([max(run(Z[i][:, h]) for h in (0, 1)) for i in Z if ev.kind[i] == 'train'], .95); print('threshold for reading only (95 % of the train demos never cross it for 0.6 s)', round(float(th), 1))
c = pd.read_csv(ROOT / 'analysis/progress_encoder/closes.csv'); c['first'] = ~c.duplicated(['i', 'h'])
for l, q in (('robot miss 1st', (c.kind == 'real') & (c.label == 'empty') & c['first']), ('robot miss later', (c.kind == 'real') & (c.label == 'empty') & ~c['first']), ('retry miss', (c.kind == 'retry') & (c.label == 'empty'))): print(l, sum(run(Z[r.i][2 * r.q:2 * r.o, r.h]) > th for r in c[q].itertuples()), '/', q.sum())
for k in ('normal', 'retry', 'real'):
    S = [(i, h, 2 * a, 2 * b) for i in np.flatnonzero(ev.kind == k) for h in (0, 1) for a, b in ev.segs(ev.holds(ev.E[i])[:, h].astype(int), 1) if b - a >= 5]; fire = [run(Z[i][a:b, h]) > th for i, h, a, b in S]; print('held', k, sum(fire), '/', len(S), 'holds, frames', f"{np.mean(np.concatenate([Z[i][a:b, h] > th for i, h, a, b in S])):.1%}")
