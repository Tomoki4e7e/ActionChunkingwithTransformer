"""Metrics of the slip diagnosis from cache/ (replay.py, replay_null.py): per-step series and per-episode table.

Ensemble: the controller's own code (ChunkPolicy._ensemble_step, --temporal-agg-weight 0.01 --gripper-agg-weight 1
--gripper-agg-fade 10) on the replayed chunks; checked against the logged commands of the OFF16K runs.
Units: arm = RMS over the 7 joints of one arm (deg); gripper = finger width (mm).

  python analysis/slip_diagnosis/analyze.py   -> metrics.csv, series.npz, check.txt
"""
import json
import sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'output/pred_error_ensemble'), str(HERE)]
import rt_control_ACT_xela as live       # noqa: E402

CACHE = HERE / 'cache'
ARM = {'L': slice(0, 7), 'R': slice(9, 16)}
WIDTH = {'L': 7, 'R': 16}
TAC = {'L': slice(126, 216), 'R': slice(36, 126)}
H, PRE, POST = 50, 40, 60
THRESH = 1.0       # deg RMS: a plan / command change counts from here on


def ensemble(chunk, S, gripper_weight=1.):
    p = live.ChunkPolicy.__new__(live.ChunkPolicy)
    p.temporal_agg, p.agg_steps, p.agg_weight, p.num_queries = True, 1, .01, H
    p.gripper_agg_weight, p.gripper_fade, p.gripper_from, p.gripper_closed = gripper_weight, 10, {}, {}
    p.chunks, p.time = deque(), 0
    p.amean, p.astd = np.zeros(216), np.ones(216)
    full = np.zeros(chunk.shape[:2] + (216,))
    full[..., :18] = chunk
    p._query = lambda rgb, state, timestep: (full[p.time], H)
    out = np.array([p.step(None, S[t])[1][:18] for t in range(len(chunk))])
    return out, dict(p.gripper_from)


def rms_deg(x):
    return np.rad2deg(np.sqrt((x ** 2).mean(-1)))


def first_above(x, start, limit=THRESH, steps=3):
    ok = np.convolve(x[start:] > limit, np.ones(steps), 'valid') == steps
    return int(np.flatnonzero(ok)[0]) if ok.any() else -1


def observed(run):
    return pd.read_csv(ROOT / 'output/online' / run / 'inference.csv',
                       usecols=[f'observed_{i}' for i in range(216)] + [f'predicted_{i}' for i in range(18)])


def episode(job):
    run, tasks, sigma = job
    d = observed(run)
    S = d[[f'observed_{i}' for i in range(216)]].to_numpy()
    logged = d[[f'predicted_{i}' for i in range(18)]].to_numpy()
    z = np.load(CACHE / f'{run}__actual.npz')
    chunk, seen, sensor = z['chunk'].astype(np.float64), z['seen'], z['sensor'].astype(np.float32)
    T = len(chunk)
    meta = json.loads((ROOT / 'output/online' / run / 'run.json').read_text())
    check = None
    if 'empty_both_offset/20261218_2350_54/policy_epoch_16000' in meta['ckpt_path']:
        same, _ = ensemble(chunk, S, meta.get('gripper_agg_weight'))
        check = (run, float(np.rad2deg(np.abs(same - logged)[:, np.r_[0:7, 9:16]]).max()), float(1000 * np.abs(same - logged)[:, [7, 16]].max()))
    cmd, _ = ensemble(chunk, S)
    plain, _ = ensemble(chunk, S, None)
    base = {}
    for s in 'LR':
        a, w = ARM[s], WIDTH[s]
        base[s] = dict(
            div_arm=np.r_[np.nan, rms_deg((chunk[1:, :-1, a] - chunk[:-1, 1:, a]).reshape(T - 1, -1))],
            div_grip=np.r_[np.nan, 1000 * np.sqrt(((chunk[1:, :-1, w] - chunk[:-1, 1:, w]) ** 2).mean(1))],
            gap_arm=rms_deg(chunk[:, 0, a] - cmd[:, a]), gap_grip=1000 * np.abs(chunk[:, 0, w] - cmd[:, w]))
        tac = slice(TAC[s].start - 18, TAC[s].stop - 18)
        tq = slice(0, 9) if s == 'L' else slice(9, 18)
        for name, c in (('tac', tac), ('tq', tq)):
            for lag in (1, 10):          # the chunk queried `lag` steps earlier, checked on the newest state
                r = np.full(T, np.nan)
                err = (sensor[:-lag, lag - 1, c] - seen[lag:, 18:][:, c]) / sigma[lag - 1, c]
                r[lag:] = np.sqrt((err ** 2).mean(1))
                base[s][f'res_{name}_{lag}'] = r
    rows, series = [], {}
    for task in tasks:
        kind, side, t0, ref, test = task['kind'], task['side'], task['t0'], task['ref'], task['test']
        other = 'R' if side == 'L' else 'L'
        end = min(T, t0 + POST, t0 + task['limit'])
        z_test = chunk if test == 'actual' else np.load(CACHE / f'{run}__{test}.npz')['chunk'].astype(np.float64)
        z_ref = chunk if ref == 'actual' else np.load(CACHE / f'{run}__{ref}.npz')['chunk'].astype(np.float64)
        c_test, c_ref = (cmd if x == 'actual' else ensemble(y, S)[0] for x, y in ((test, z_test), (ref, z_ref)))
        p_test, p_ref = (plain if x == 'actual' else ensemble(y, S, None)[0] for x, y in ((test, z_test), (ref, z_ref)))
        row = dict(run=run, kind=kind, side=side, t0=t0, valid=end - t0, own=check is not None, **task.get('info', {}))
        late = slice(t0 + 5, max(end, t0 + 6))
        for who, s in (('same', side), ('other', other)):
            a, w = ARM[s], WIDTH[s]
            D = z_test[..., a] - z_ref[..., a]
            raw0, raw10 = rms_deg(D[:, 0]), rms_deg(D[:, 10])
            rawmax = rms_deg(D).max(1)
            com, com_plain = rms_deg(c_test[:, a] - c_ref[:, a]), rms_deg(p_test[:, a] - p_ref[:, a])
            for n, x in (('raw0', raw0), ('raw10', raw10), ('rawmax', rawmax), ('cmd', com), ('cmdplain', com_plain)):
                row[f'{who}_{n}'] = x[late].mean()
                row[f'{who}_{n}_peak'] = x[t0:end].max()
                f = first_above(x[:end], t0)
                row[f'{who}_{n}_first'] = f
            # planned travel of this arm within the chunk, with the test input relative to the reference input
            go_t, go_r = z_test[late, -1, a] - z_test[late, 0, a], z_ref[late, -1, a] - z_ref[late, 0, a]
            row[f'{who}_travel_ref'] = rms_deg(go_r).mean()
            row[f'{who}_travel_ratio'] = float((go_t * go_r).sum() / (go_r ** 2).sum())
            row[f'{who}_opens'] = float((z_test[late][..., w] > .035).any(1).mean())
            row[f'{who}_opens_head'] = float((z_test[late][:, :10, w] > .035).any(1).mean())
            row[f'{who}_opens_ref'] = float((z_ref[late][:, :10, w] > .035).any(1).mean())
            row[f'{who}_cmd_open_first'] = first_above(1000 * c_test[:end, w], t0, 35.)
            row[f'{who}_cmd_open_ref_first'] = first_above(1000 * c_ref[:end, w], t0, 35.)
            series[f'{run}|{kind}|{side}|{who}'] = np.stack([np.pad(x[max(0, t0 - PRE):t0 + POST], (max(0, PRE - t0), max(0, t0 + POST - T)), constant_values=np.nan)
                                                             for x in (raw0, raw10, rawmax, com, com_plain)])
        for s_name, s in (('same', side), ('other', other)):
            for name, x in base[s].items():
                row[f'{s_name}_{name}_pre'] = np.nanmean(x[t0 - 25:t0 - 5])
                row[f'{s_name}_{name}_post'] = np.nanmean(x[t0:min(end, t0 + 25)])
        rows.append(row)
    return rows, series, check


def sigma_demo():
    """(50, 198) RMS prediction error on the held-out demonstrations, per chunk index and sensor channel."""
    events = pd.read_csv(HERE / 'events.csv').run.tolist()
    total, count = np.zeros((H, 198)), np.zeros((H, 1))
    for path in sorted(CACHE.glob('*_sock_*__actual.npz')):
        if path.stem.split('__')[0] in events:      # demonstrations with a contact loss are not a normal reference
            continue
        z = np.load(path)
        sensor, seen = z['sensor'].astype(np.float32), z['seen'][:, 18:]
        for j in range(H):
            n = len(seen) - 1 - j
            if n > 0:
                total[j] += ((sensor[:n, j] - seen[1 + j:]) ** 2).sum(0)
                count[j] += n
    return np.maximum(np.sqrt(total / count), 1e-3).astype(np.float32)


def main():
    events, controls = pd.read_csv(HERE / 'events.csv'), pd.read_csv(HERE / 'controls.csv')
    sigma = sigma_demo()
    jobs = []
    for e in events[events.src == 'real'].itertuples():
        kind = 'slip_mid' if e.closed_after >= 40 else 'slip_end'
        info = dict(before=e.before, after=e.after, closed_after=e.closed_after)
        base = dict(side=e.side, t0=int(e.onset), limit=int(e.both_closed_after), info=info)
        jobs.append((e.run, [dict(base, kind=kind, test='actual', ref='held'), dict(base, kind=kind + '_tq', test='actual', ref='heldtq')], sigma))
    for c in controls[controls.src == 'real'].itertuples():
        middle, tasks = (int(c.start) + int(c.end)) // 2, []
        S = observed(c.run)
        for side in 'LR':
            closes = np.flatnonzero(S[f'observed_{WIDTH[side]}'] < .010)
            common = dict(side=side, ref='actual')
            tasks += [dict(common, kind='null', t0=middle, limit=int(c.end) - middle, test=f'null{side}'),
                      dict(common, kind='synthetic', t0=middle, limit=int(c.end) - middle, test=f'lost{side}'),
                      dict(common, kind='early', t0=int(closes[0]) + 8, limit=POST, test=f'early{side}')]
        jobs.append((c.run, tasks, sigma))
    with Pool(8) as pool:
        results = pool.map(episode, jobs, chunksize=2)
    d = pd.DataFrame([r for rows, _, _ in results for r in rows])
    d.to_csv(HERE / 'metrics.csv', index=False, float_format='%.4g')
    np.savez_compressed(HERE / 'series.npz', **{k: v for _, s, _ in results for k, v in s.items()})
    checks = pd.DataFrame([c for _, _, c in results if c], columns=['run', 'max_arm_deg', 'max_grip_mm'])
    (HERE / 'check.txt').write_text('ensemble of the replayed chunks against the logged command, OFF16K runs\n' + checks.to_string() + '\n')
    print(checks.describe().loc[['count', '50%', 'max']])
    pd.set_option('display.width', 250, 'display.max_columns', 60)
    g = d.groupby(['kind', 'side'])
    cols = ['raw0', 'raw10', 'rawmax', 'cmd', 'cmdplain', 'rawmax_first', 'raw0_first', 'cmd_first', 'travel_ref', 'travel_ratio', 'opens_head', 'opens_ref']
    for who in ('same', 'other'):
        print(who); print(g[[f'{who}_{c}' for c in cols]].median().rename(columns=lambda x: x[len(who) + 1:]).assign(n=g.size()).round(2).to_string())
    print(g[[f'same_{c}_{p}' for c in ('div_arm', 'div_grip', 'gap_arm', 'gap_grip', 'res_tac_1', 'res_tac_10', 'res_tq_1', 'res_tq_10') for p in ('pre', 'post')]].median().rename(columns=lambda x: x[5:]).round(2).T.to_string())


if __name__ == '__main__':
    main()
