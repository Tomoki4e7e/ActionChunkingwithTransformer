"""How much would the random blocks really change, on the recorded ④ runs (open loop: plans of the recorded states)?  -> out/stats.txt, out/segments.csv
Every possible block (10 steps, or argv 1) (all start offsets >= 50) x every candidate is simulated with the controller's own classes: 2 deg limit, 3-step blend, binary grippers
started from the state the average alone would have. phase of a block = state of the hands at its start, from the touch labels of offline_selector/data.py:
reach = no hand has closed yet; miss = a hand is closed and empty; hold = a hand holds, none is empty; free = all open after the first close."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '4')
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/offline_selector'), str(ROOT / 'analysis/miss_cause')]
from data import closes, candidates, CACHE, np, pd
import rt_control_ACT_collect as col, rt_control_ACT_xela as xela
import geometry
A, SEG = col.ARMS, int(sys.argv[1]) if len(sys.argv) > 1 else 10; TAG = '' if SEG == 10 else f'_{SEG}'
CH = {s: geometry.chain(s) for s in 'LR'}


def point(side, q):
    """gripper point in the torso frame (m); URDF v5, not validated on the robot: use differences only"""
    m, i = np.eye(4), 0
    for fixed, axis, _ in CH[side]:
        m = m @ fixed
        if axis is not None: m = m @ geometry.axis_rot(axis, q[i]); i += 1
    assert i == 7; return (m @ np.array([.181, 0, -.04, 1]))[:3]


def average_state(W, S):
    """closed flags (T,2) and commanded widths of BinaryGrippers fed with the average"""
    g = xela.BinaryGrippers(); C, X = [], []
    for t in range(len(W)): c = np.zeros(18); c[col.WIDTHS] = W[t]; g.apply(c, S[t]); C.append([g.closed[i] for i in col.WIDTHS]); X.append([g.width[i] for i in col.WIDTHS])
    return np.array(C), np.array(X)


rows = []; runs = []
for f in sorted(CACHE.glob('real__eval_m4*.npz')):
    z = np.load(f); name = f.stem[6:]; S = z['S'].astype(float); T = len(S); K = candidates(z['P'][..., :18])[:, :, 0].astype(float); q = closes(S); C, X = average_state(K[:, 0][:, col.WIDTHS], S)
    st = np.full((T, 2), 'open', object)
    for c in q: st[c['close']:c['open'] if c['open'] > 0 else T, 'LR'.index(c['side'])] = 'miss' if c['label'] in ('empty', 'none') else 'hold' if c['label'] == 'grasp' else 'short'
    since = np.full((T, 2), 10**6)
    for c in q: i = 'LR'.index(c['side']); since[c['close']:c['open'] if c['open'] > 0 else T, i] = np.arange((c['open'] if c['open'] > 0 else T) - c['close'])
    first = min([c['close'] for c in q] or [T]); runs.append(dict(run=name, set='plain' if 'm4bin' in name else 'rule', T=T, closes=len(q), misses=sum(c['label'] in ('empty', 'none') for c in q), first_miss=sum(c['label'] in ('empty', 'none') and c['n'] == 1 for c in q), miss_steps=int((st == 'miss').any(1).sum())))
    for t0 in range(50, T - SEG + 1):
        s = st[t0]; ph = 'miss' if 'miss' in s else 'hold' if 'hold' in s else 'reach' if t0 < first else 'free'; hold2 = (s == 'hold').sum()
        ms = min([since[t0, i] for i in (0, 1) if s[i] == 'miss'] or [-1])
        for k, n in enumerate(col.NAMES, 1):
            lim = col.ArmLimiter(); g = xela.BinaryGrippers(); g.closed = dict(zip(col.WIDTHS, C[t0 - 1])); g.width = dict(zip(col.WIDTHS, X[t0 - 1])); dev, raw, op, cl, cut = [], [], np.zeros(2, int), np.zeros(2, int), 0
            for t in range(t0, t0 + SEG):
                c = K[t, 0].copy(); c[col.WIDTHS] = K[t, k][col.WIDTHS]; out, m = lim.apply(c, n, K[t, k]); g.apply(out, S[t]); dev.append(out[A] - K[t, 0][A]); raw.append(K[t, k][A] - K[t, 0][A]); now = np.array([g.closed[i] for i in col.WIDTHS]); op += C[t] & ~now; cl += ~C[t] & now; cut += m[0] != 0
            dev, raw = np.rad2deg(np.array(dev)), np.rad2deg(np.array(raw)); e = [1000 * np.linalg.norm(point('LR'[i], K[t][0][A][7 * i:7 * i + 7] + np.deg2rad(dev[-1][7 * i:7 * i + 7])) - point('LR'[i], K[t][0][A][7 * i:7 * i + 7])) for i in (0, 1)] if t0 % 5 == 0 else [np.nan] * 2
            rows.append(dict(run=name, set=runs[-1]['set'], t0=t0, cand=n, phase=ph, hold2=hold2, since=ms, raw=np.abs(raw).max(), exe=np.abs(dev).max(), rms=np.sqrt((dev[-1]**2).mean()), cut=cut / SEG, mm=max(e),
                             openL=op[0], openR=op[1], closeL=cl[0], closeR=cl[1], miss_opened=max([op[i] for i in (0, 1) if s[i] == 'miss'] or [0]), hold_opened=max([op[i] for i in (0, 1) if s[i] == 'hold'] or [0])))
    print(name, flush=True)
d = pd.DataFrame(rows); r = pd.DataFrame(runs); d.to_csv(HERE / 'out' / f'segments{TAG}.csv.gz', index=False, float_format='%.4g'); r.to_csv(HERE / 'out/runs.csv', index=False)
