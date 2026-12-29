"""README 4: A, B and C on the recorded inputs of the robot runs of the 12-24 model, through the program code (rt_control_ACT_rereach.RereachPolicy).
Evaluation only: nothing here changes a weight or a threshold. The recorded hand moved by A (or another setting), so this shows commands, not success.
  python replay.py plans          ACT plans of the runs that are not cached yet -> cache/<run>.npz
  python replay.py run i n        part i of n -> out/replay/<run>.csv.gz, one row per step, hand and re-reach (10 steps before to 20 after)"""
import sys, time
from pathlib import Path
ME = Path(__file__).resolve().parent; R = ME.parents[1]
sys.path[:0] = [str(R / 'src'), str(R / 'analysis/real_1224/ensemble_cause')]
import os; os.chdir(R)
import numpy as np, pandas as pd, torch, cv2
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from common import pos
from reach_data import CKPT
from rereach import SIDES, ContactModel, RereachArms
from rt_control_ACT_rereach import RereachPolicy
from tactile_empty_pattern import EmptyPattern
torch.set_num_threads(2); cv2.setNumThreads(1)
ON, CACHED = R / 'output/online', R / 'analysis/real_1224/ensemble_cause/out'; COLS = [f'observed_{i}' for i in range(216)]
runs = lambda: sorted(p.name for p in ON.glob('eval_m4*') if (p / 'inference.csv').is_file())
picture = lambda run, step: cv2.cvtColor(cv2.imread(str(ON / run / 'inputs' / f'{int(step):06d}.png')), cv2.COLOR_BGR2RGB)
table = lambda run, extra=(): pd.read_csv(ON / run / 'inference.csv', usecols=COLS + ['step', 'image_monotonic_s', *extra])


class Picture:      # read only when the program looks at it
    def __init__(self, run, step): self.of = run, step
    def __array__(self, dtype=None, copy=None): return picture(*self.of)


class Replay(RereachPolicy):
    def __init__(self, mode, contact, scorer):
        self.temporal_agg, self.agg_steps, self.agg_weight, self.num_queries = True, 1, .01, 50
        self.gripper_agg_weight, self.gripper_from, self.gripper_closed, self.gripper_fade = 1., {}, {}, 10
        self.pending, self.chunks, self.time, self.amean, self.astd = deque(), deque(), 0, np.zeros(18), np.ones(18)
        self.rereach = RereachArms(mode, contact, scorer)
    _denormalize = staticmethod(np.array)
    def _query(self, rgb, state, t): return self.now, 50


def contact():
    return ContactModel(R / 'log/jepa_reach/contact_width.npz', np.load(CKPT.with_name('dataset_stats.npz'))['qpos_std'], EmptyPattern(CKPT.with_name('tactile_empty_pattern.npz')))


def make_plans():
    from regrasp_reach_eval import Planner
    planner = Planner(CKPT, 'cuda:0'); (ME / 'cache').mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        for r in runs():
            if (CACHED / f'{r}.npz').is_file() or (ME / f'cache/{r}.npz').is_file(): continue
            d = table(r); S = d[COLS].to_numpy(np.float32); out = []
            for a in range(0, len(S), 64): out.append(planner(list(S[a:a + 64]), list(pool.map(lambda s: picture(r, s), d.step[a:a + 64])))[..., :18].astype(np.float32))
            np.savez(ME / f'cache/{r}.npz', C=np.concatenate(out)); print(r, len(S), flush=True)


def replay(run, model, scorer):
    d = table(run, [f'predicted_{i}' for i in range(18)]); S, t0 = d[COLS].to_numpy(), d.image_monotonic_s.to_numpy(); f = CACHED / f'{run}.npz'
    C = np.load(f if f.is_file() else ME / f'cache/{run}.npz')['C'].astype(np.float64); assert len(C) == len(S)
    cut, commands, logs, ms = np.r_[False, np.diff(t0) > .5], {}, {}, []
    for name, mode in (('A', 'current'), ('B', 'latest'), ('C', 'jepa')):
        p = Replay(mode, model, scorer if mode == 'jepa' else None); out, log, step = [], [], p.rereach.step
        p.rereach.step = lambda *a, **k: (lambda x: (log.append(x[1]), x)[1])(step(*a, **k))
        for t in range(len(S)):
            if cut[t]: p.reset()
            p.now = C[t]; begin = time.perf_counter(); out.append(p._ensemble_step(Picture(run, d.step[t]), S[t], t)[1])
            if mode == 'jepa' and (log[-1]['left']['active'] or log[-1]['right']['active']): ms.append(1000 * (time.perf_counter() - begin))
        commands[name], logs[name] = np.array(out), log
    logged = d[[f'predicted_{i}' for i in range(18)]].to_numpy(); arms = np.r_[0:7, 9:16]; rows = []
    fit = np.rad2deg(np.abs(commands['A'][:, arms] - logged[:, arms])).max(1)
    for side, spec in SIDES.items():
        on = np.array([l[side]['active'] for l in logs['A']]); assert all((np.array([l[side]['active'] for l in logs[k]]) == on).all() for k in 'BC')
        near = np.convolve(on, np.ones(31), 'full')[:len(on) + 30]; keep = np.array([on[max(0, t - 20):t + 11].any() for t in range(len(on))]); arm = spec['arm']
        for t in np.flatnonzero(keep):
            a, c = logs['A'][t][side], logs['C'][t][side]; r = dict(run=run, side=side, t=t, time=t0[t], cut=cut[t], width=S[t, spec['width']], shortage=a['shortage'], event=a['event'] or '', active=a['active'], reopened=a['reopened'], misses=a['misses'], level=c['level'],
                newest_from=t, C_from=' '.join(str(t - g) for g in c['ages']), C_age=' '.join(map(str, c['ages'])), C_error=' '.join(f'{v:.3g}' for v in c['errors']), C_weight=' '.join(f'{v:.4f}' for v in c['weights']), older=1 - c['weights'][-1] if c['weights'] else 0.)
            for j in range(7): r[f'hand_j{j + 1}'] = S[t, arm][j]; r.update({f'{k}_j{j + 1}': commands[k][t, arm][j] for k in 'ABC'})
            rows.append(r)
    if rows: pd.DataFrame(rows).to_csv(ME / f'out/replay/{run}.csv.gz', index=False, float_format='%.6g')
    print(run, len(S), 'steps; rebuilt A against the logged command: median %.4f, p99 %.3f deg' % (np.median(fit), np.percentile(fit, 99)), '| events', {s: [(t, l[s]['event']) for t, l in enumerate(logs['A']) if l[s]['event']][:4] for s in SIDES},
          '| C time per step ms median %.1f p99 %.1f' % (np.median(ms), np.percentile(ms, 99)) if ms else '', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'plans': make_plans()
    else:
        from jepa_reach import JepaScorer
        (ME / 'out/replay').mkdir(parents=True, exist_ok=True); i, n = int(sys.argv[2]), int(sys.argv[3]); model, scorer = contact(), JepaScorer(R / 'log/jepa_reach/jepa.pt', 'cuda:0')
        for r in runs()[i::n]: replay(r, model, scorer)
