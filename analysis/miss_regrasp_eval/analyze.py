"""Tables of rollout.py: opening, back-off, re-close; comparison with what the robot did in the r1 / r2 runs.

Per rollout, hand of the scene, 100 steps from the close:
  open      first step at which the binary command starts to open (> 5 mm)
  back      largest progress towards the recorded arm pose 1.5 s before the close while open, as a share of that distance
            (0 = stays, 1 = back at the pose)
  reclose   first step after the opening at which the command is closed (< 10 mm) again
  shift     arm pose at the re-close against the first close (deg RMS)
  success   open, back >= 0.3, re-close, all within the window (the 0.3 of docs/real_robot_tacoffset.md §0.2)
  python analyze.py -> results.csv, table.csv, robot.csv
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARM, COL = {'L': slice(0, 7), 'R': slice(9, 16)}, {'L': 0, 'R': 1}
rms = lambda x: np.rad2deg(np.sqrt((np.asarray(x) ** 2).mean(-1)))


def events(grip, arm, pose, before):
    """grip (T,) binary width, arm (T, 7), pose at the close, pose 1.5 s earlier."""
    o = np.flatnonzero(grip > .005)
    o = o[np.r_[True, np.diff(o) > 1]] if len(o) else o
    row = dict(open=-1, back=np.nan, excursion=np.nan, reclose=-1, shift=np.nan, opens=len(o), ref_dist=rms(before - pose))
    if len(o):
        c = np.flatnonzero((grip[o[0] + 3:] < .010))
        end = o[0] + 3 + int(c[0]) if len(c) else len(grip)
        to = before - pose
        part = arm[o[0]:end] - pose
        row.update(open=int(o[0]), back=float((part @ to / (to @ to)).max()), excursion=float(rms(part).max()))
        if len(c):
            row.update(reclose=end, shift=float(rms(arm[end] - pose)))
    row['success'] = bool(row['open'] >= 0 and row['reclose'] >= 0 and row['back'] >= .3)
    return row


def recorded(run, cache={}):
    if run not in cache:
        cache[run] = pd.read_csv(ROOT / 'output/online' / f'eval_{run}' / 'inference.csv', usecols=[f'observed_{i}' for i in range(18)]).to_numpy()
    return cache[run]


if __name__ == '__main__':
    rows = []
    for f in sorted(glob.glob(str(HERE / 'out/group*.npz'))):
        z = np.load(f)
        for i, (run, side, c, mode) in enumerate(z['scenes']):
            S, c, a = recorded(run), int(c), ARM[side]
            other = 'R' if side == 'L' else 'L'
            for j, name in enumerate(z['configs']):
                for loop, cmd in enumerate((z['closed'], z['opened'])):
                    x, plain = cmd[i, j].astype(float), cmd[i, 1].astype(float)
                    r = events(z['grips'][loop, i, j, :, COL[side]], x[:, a], S[c, a], S[c - 15, a])
                    g = z['grips'][loop, i, j, :, COL[other]]
                    rows.append(dict(run=run, side=side, mode=mode, config=str(name), loop=('closed', 'open')[loop], **r,
                                     other_diff=rms(x[:, ARM[other]] - plain[:, ARM[other]]).max(), other_travel=rms(x[-1, ARM[other]] - S[c, ARM[other]]),
                                     other_closes=bool(((g[1:] < .010) & (g[:-1] >= .010)).any()), jump=np.rad2deg(np.abs(np.diff(x[:, a], axis=0)).max())))
    d = pd.DataFrame(rows)
    d.to_csv(HERE / 'results.csv', index=False, float_format='%.4g')
    ok = d.assign(opened=d.open >= 0, reclosed=d.reclose >= 0, back_ok=d.back >= .3, t_open=d.open.where(d.open >= 0), t_reclose=d.reclose.where(d.reclose >= 0))
    t = ok.groupby(['loop', 'mode', 'side', 'config'], sort=False).agg(n=('run', 'size'), opened=('opened', 'sum'), t_open=('t_open', 'median'), back_ok=('back_ok', 'sum'), back=('back', 'median'),
        excursion=('excursion', 'median'), reclosed=('reclosed', 'sum'), t_reclose=('t_reclose', 'median'), shift=('shift', 'median'), success=('success', 'sum'), opens=('opens', 'median'),
        other_diff=('other_diff', 'median'), other_travel=('other_travel', 'median'), other_closes=('other_closes', 'sum'), jump=('jump', 'max'))
    t.to_csv(HERE / 'table.csv', float_format='%.3g')
    pd.set_option('display.width', 250, 'display.max_rows', 400, 'display.max_columns', 40)
    main_cfg = ['raw', 'plain', 'w0.1_f10', 'w0.3_f10', 'w1_f1', 'w1_f5', 'w1_f10', 'w1_f20', 'w1_f30', 'w3_f10']
    for loop in ('closed', 'open'):
        print(loop); print(t.loc[loop][t.loc[loop].index.get_level_values('config').isin(main_cfg)].round(2).to_string())
    # the robot itself: r1 (fingers only) and r2 (deployed) runs whose first close is empty, against the rollouts of the same scenes
    c = pd.read_csv(ROOT / 'analysis/empty_regrasp/closes.csv', keep_default_na=False, na_values=['']); robot = []
    for (run, side), g in c[c.run.str.contains('kr')].groupby(['run', 'side']):
        if g.label.iloc[0] != 'empty': continue
        S, k = recorded(run), int(g.close.iloc[0])
        r = events(np.where(S[k:k + 100, {'L': 7, 'R': 16}[side]] > .010, .05, 0.), S[k:k + 100, ARM[side]], S[k, ARM[side]], S[k - 15, ARM[side]])
        sim = d[(d.run == run) & (d.side == side) & (d.config == 'w1_f10') & (d.loop == 'closed') & (d['mode'] == 'real')]
        q = sim.iloc[0] if len(sim) else {}
        robot.append(dict(run=run, side=side, **{f'robot_{k}': r[k] for k in ('open', 'back', 'reclose', 'shift', 'opens')}, **{f'sim_{k}': q.get(k) for k in ('open', 'back', 'reclose', 'shift', 'opens')}))
    robot = pd.DataFrame(robot); robot.to_csv(HERE / 'robot.csv', index=False, float_format='%.3g'); print(robot.round(2).to_string())
