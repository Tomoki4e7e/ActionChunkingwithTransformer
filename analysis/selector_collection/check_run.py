#!/usr/bin/env python3
"""Integrity check after a collection run (CPU, reads only): python3 analysis/selector_collection/check_run.py output/online/<run> [...]
Recomputes the schedule, the average, the candidates and the commands from the saved plans and compares them with the log.
Ends with OK / NG per run; exit status 1 if any run is NG."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
BANDS = {'newest': (0, 1), 'age1_4': (1, 5), 'age5_14': (5, 15), 'age15_29': (15, 30), 'age30_49': (30, 50)}
ARMS, WIDTHS = np.r_[0:7, 9:16], [7, 16]


def table(path):
    with path.open(newline='') as file:
        rows = list(csv.reader(file))
    return {n: [r[i] for r in rows[1:]] for i, n in enumerate(rows[0])}, len(rows) - 1


def block(t, name):
    return np.array([[float(v or 'nan') for v in t[f'{name}_{i}']] for i in range(18)]).T


def grippers(selected, observed, held):
    """the 2-value gripper command, written again here: close < 25 mm, open > 35 mm, 3 steps per stroke"""
    out, closed, width = np.full((len(selected), 2), np.nan), [None, None], [0., 0.]
    for t in range(len(selected)):
        for j, i in enumerate(WIDTHS):
            if held[t]:
                out[t, j] = width[j] if closed[j] is not None else np.nan
                continue
            if closed[j] is None:
                width[j] = float(np.clip(observed[t, j], 0, .05)); closed[j] = width[j] < .025
            closed[j] = True if selected[t, i] < .025 else False if selected[t, i] > .035 else closed[j]
            width[j] = float(np.clip(0. if closed[j] else .05, width[j] - .05 / 3, width[j] + .05 / 3)); out[t, j] = width[j]
    return out


def check(run):
    bad, note = [], []

    def need(ok, text):
        if not ok:
            bad.append(text)
    for name in ('run.json', 'selector.json', 'selector.csv', 'inference.csv', 'raw_state.csv', 'chunks.f32'):
        if not (run / name).is_file():
            return [f'{name} がない'], note
    args, plan = json.loads((run / 'run.json').read_text()), json.loads((run / 'selector.json').read_text())
    s, n = table(run / 'selector.csv'); inf, m = table(run / 'inference.csv')
    if n == 0:
        return ['ステップが 1 つも記録されていない'], note
    q, w = plan['chunk_shape']; size = (run / 'chunks.f32').stat().st_size
    need(size == n * q * w * 4, f'chunks.f32 の大きさが {n} ステップ分と合わない（{size} バイト）'); need(m == n, f'inference.csv {m} 行、selector.csv {n} 行')
    need([int(v) for v in s['step']] == list(range(n)), 'ステップ番号が連続していない')
    need(all((run / 'inputs' / f'{t:06d}.png').is_file() for t in range(n)), '入力画像が足りない')
    if bad:
        return bad, note
    col = lambda k, f=float: np.array([f(v) for v in s[k]])
    # schedule from the seed
    from rt_control_ACT_collect import CKPT_SHA256, Schedule
    sch = Schedule(args['selector_seed'], args['steps'], args['segment_steps'], args['vary_prob'])
    need(sch.blocks == plan['blocks'], '予定表がシードから作り直したものと違う'); need(plan['ckpt_sha256'] == CKPT_SHA256, 'チェックポイントが ④ ではない')
    at = [sch.at(t) for t in range(n)]; need(all(int(s['block'][t]) == a[0] and s['scheduled'][t] == a[2] and abs(float(s['probability'][t]) - a[3]) < 1e-12 for t, a in enumerate(at)), '予定・確率の記録が予定表と違う')
    # plans -> average and candidates
    P = np.memmap(run / 'chunks.f32', np.float32, 'r', shape=(n, q, w)); mean, std = np.array(plan['action_mean'])[:18], np.array(plan['action_std'])[:18]
    age, held = col('policy_t', int), col('held', int).astype(bool); avg, sel, before, cmd = (block(s, k) for k in ('avg', 'selected', 'before_cap', 'command')); cand = {k: block(s, k) for k in BANDS}; worst = 0.
    plans = []                      # (age at the query, plan), oldest first
    for t in range(n):
        lost = np.isnan(P[t, 0, 0])
        if lost: continue           # no plan at this step (held)
        if plans and age[t] <= plans[-1][0]: plans = []
        plans.append((age[t], np.array(P[t, :, :18]))); plans = [x for x in plans if age[t] - x[0] < q]
        c = np.stack([p[age[t] - a] for a, p in plans]); g = np.exp(-.01 * np.arange(len(c))); g /= g.sum(); worst = max(worst, np.abs(g @ c * std + mean - avg[t]).max())
        for k, (lo, hi) in BANDS.items():
            c = [p[age[t] - a] for a, p in plans if lo <= age[t] - a < hi]
            if c: worst = max(worst, np.abs(np.mean(np.stack(c).astype(float), 0) * std + mean - cand[k][t]).max())
            else: need(np.isnan(cand[k][t]).all(), f'step {t}: {k} は計画がないのに値がある')
    need(worst < 1e-6, f'平均・候補が保存した計画から再現できない（最大差 {worst:.2g}）')
    ex = np.array(s['executed']); ok = ~held; ref = np.array([avg[t] if ex[t] == 'avg' else cand[ex[t]][t] for t in range(n)])
    need(np.array_equal(ref[ok], sel[ok]), '使った予測の値が、記録した選択と違う')
    need(all(e in (a[2], 'avg') for e, a in zip(ex, at)), '予定にない候補が使われた')
    # limits
    lim, cap = args['arm_limit_deg'] + 1e-6, args['step_cap_deg'] + 1e-6; far = np.rad2deg(np.abs(before - avg)[ok][:, ARMS]).max(); jump = np.rad2deg(np.abs(np.diff(cmd[:, ARMS], axis=0))); jump = np.nanmax(jump) if n > 1 else 0.
    need(far <= lim, f'平均からの差が制限を超えた（{far:.2f} 度）'); need(jump <= cap, f'1 ステップの変化が制限を超えた（{jump:.2f} 度）')
    obs = np.array([[float(v) for v in inf[f'observed_{i}']] for i in WIDTHS]).T; g = grippers(sel, obs, held); need(np.nanmax(np.abs(g - cmd[:, WIDTHS])) < 1e-9, 'グリッパーの指令が再現できない')
    pub = np.array(s['published']) == '1'
    if args['execute']:
        need(pub[ok].all(), '送られていないステップがある')
    else:
        need(not pub.any(), '--execute なしなのに送信の記録がある'); note.append('指令なしの確認（ロボットには送っていない）')
    # timing and counts
    dt = np.diff(col('monotonic_s')); total = col('work_ms')[:-1] + col('last_log_ms')[1:]
    if n > 1:
        need(np.percentile(total, 99) < 100, f'計算と保存の 99% 点が {np.percentile(total, 99):.0f} ms（100 ms 以上）'); need((dt > .3).sum() <= 2, f'0.3 秒を超える間隔が {(dt > .3).sum()} 回')
        note.append(f'間隔 中央値 {1000 * np.median(dt):.0f} ms・最大 {1000 * dt.max():.0f} ms、計算と保存 99% 点 {np.percentile(total, 99):.0f} ms・最大 {total.max():.0f} ms')
    whole = [b for b in range(n // sch.segment)]; var = [b for b in whole if sch.blocks[b] != 'avg']; seg = lambda b: slice(b * sch.segment, (b + 1) * sch.segment); done = [b for b in var if (ex[seg(b)] == sch.blocks[b]).all()]
    note.append(f'{n} ステップ、変える予定の区間 {len(var)}、そのとおり実行 {len(done)}'); need(len(var) == len(done) or any(s['reason']), '変える区間が実行されていないのに理由がない')
    note.append('平均に戻した理由: ' + (', '.join(f'{k} {v}' for k, v in sorted({r: s['reason'].count(r) for r in set(s['reason']) if r}.items())) or 'なし') + '（plans = 開始後 50 ステップの待ち）')
    v = ex != 'avg'; note.append(f'候補を使ったステップ {v.sum()}（2 度の制限が効いた割合 {100 * np.mean(col("arm_limited", int)[v] != 0) if v.any() else 0:.0f} %）、1 ステップの制限が効いた {(col("step_capped", int) != 0).sum()} 回、保持 {held.sum()} 回')
    return bad, note


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    status = 0
    for arg in sys.argv[1:]:
        bad, note = check(Path(arg)); print(f'{"NG" if bad else "OK"}  {arg}'); [print('   ', x) for x in note]; [print('    NG:', x) for x in bad]; status |= bool(bad)
    sys.exit(status)
