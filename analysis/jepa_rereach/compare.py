"""README 4: numbers from out/replay/*.csv.gz -> out/compare.txt. Commands on recorded inputs; the recorded hand followed A, so no success rate follows from this."""
from replay import ME, R, pos, SIDES
import numpy as np, pandas as pd
rng = np.random.default_rng(0); out = []; say = lambda s: (print(s), out.append(s)); J = lambda k: [f'{k}_j{j}' for j in range(1, 8)]
def ci(x):
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) < 3: return f'n={len(x)}'
    b = [rng.choice(x, len(x)).mean() for _ in range(3000)]; return f'{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]'
at = pd.read_csv(R / 'analysis/real_1224/regrasp/attempts.csv'); rows, regr = [], []
for f in sorted((ME / 'out/replay').glob('*.csv.gz')):
    if 'newavg' in f.name: continue                                       # those runs moved with another arm average
    for side, g in pd.read_csv(f).groupby('side'):
        g = g.set_index('t').sort_index(); run = f.name[:-7]; P = {k: pos(g[J(k)].to_numpy(), side[0].upper()) for k in ('A', 'B', 'C', 'hand')}; q = {k: np.rad2deg(g[J(k)].to_numpy()) for k in 'ABC'}
        t = g.index.to_numpy(); step = np.r_[False, (np.diff(t) == 1) & ~g.cut.to_numpy()[1:]]; active = g.active.to_numpy(); full = active & (g.level.to_numpy() >= 1); opened = g.width.to_numpy() > .035
        ok2 = step & np.r_[False, step[:-1]]; since = np.full(len(g), 999); last = None
        for i in range(len(g)): last = i if g.event.iloc[i] in ('miss', 'grasp') else last; since[i] = i - last if last is not None else 999
        for phase, m in (('closed on nothing', full & ~opened), ('open again', full & opened)):
            i = np.flatnonzero(m & ok2)
            if len(i) < 5: continue
            r = dict(run=run, side=side, phase=phase, steps=len(i), older=g.older.to_numpy()[i].mean(), BC=np.linalg.norm(P['C'][i] - P['B'][i], axis=1).mean(), AB=np.linalg.norm(P['A'][i] - P['B'][i], axis=1).mean())
            for k in 'ABC': r[f'{k}_shake'] = np.linalg.norm(P[k][i] - 2 * P[k][i - 1] + P[k][i - 2], axis=1).mean(); r[f'{k}_deg'] = np.abs(q[k][i] - q[k][i - 1]).max(1).mean(); r[f'{k}_max'] = np.abs(q[k][i] - q[k][i - 1]).max(); r[f'{k}_lead'] = np.linalg.norm(P[k][i] - P['hand'][i], axis=1).mean()
            rows.append(r)
        i = np.flatnonzero((since <= 10) & step)
        if len(i): rows.append(dict(run=run, side=side, phase='change-over', steps=len(i), **{f'{k}_max': np.abs(q[k][i] - q[k][i - 1]).max() for k in 'ABC'}))
        for e in np.flatnonzero(g.event == 'grasp'):                       # a later close that held: where did the commands point while open?
            c = e
            while c > 0 and g.width.iloc[c - 1] < .025 and step[c]: c -= 1
            lab = at[(at.run == run) & (at.side == side[0].upper()) & (at.close.sub(t[c]).abs() <= 3)].label.tolist(); goal = P['hand'][c]; i = c - 1; ii = []
            while i > 0 and step[i] and g.width.iloc[i] >= .025: ii.append(i); i -= 1
            ii = np.array([x for x in ii if active[x]], int)
            if len(ii) < 5: continue
            to = goal - P['hand'][ii]; far = np.linalg.norm(to, axis=1); use = far > 5
            if not use.any(): continue
            u = to[use] / far[use, None]; r = dict(run=run, side=side, close=t[c], label=lab[0] if lab else 'no label', steps=len(ii), need=far.max())
            for k in 'ABC': v = P[k][ii][use] - P['hand'][ii][use]; r[k + '_toward'] = (v * u).sum(1).mean(); r[k + '_off'] = np.linalg.norm(P[k][ii] - goal, axis=1).mean()
            r['hold_off'] = far.mean(); regr.append(r)
D, G = pd.DataFrame(rows), pd.DataFrame(regr); D.to_csv(ME / 'out/compare_runs.csv', index=False, float_format='%.4g'); G.to_csv(ME / 'out/compare_regrasps.csv', index=False, float_format='%.4g')
for side in ('right', 'left'):
    for phase in ('closed on nothing', 'open again'):
        g = D[(D.side == side) & (D.phase == phase)]; say(f'\n== {side}, {phase}: {len(g)} runs, {g.steps.sum():.0f} steps (after the change-over)')
        if len(g) < 3: continue
        say('  shake of the command (2nd difference of the hand position, mm): ' + ', '.join(f'{k} {g[k + "_shake"].mean():.2f}' for k in 'ABC') + f' | B - A {ci(g.B_shake - g.A_shake)}, C - B {ci(g.C_shake - g.B_shake)}, C / B {(g.C_shake / g.B_shake).mean():.2f}')
        say('  joint change per step, deg (mean of the fastest joint / largest seen): ' + ', '.join(f'{k} {g[k + "_deg"].mean():.2f} / {g[k + "_max"].max():.1f}' for k in 'ABC'))
        say('  command ahead of the hand (mm): ' + ', '.join(f'{k} {g[k + "_lead"].mean():.1f}' for k in 'ABC') + f'; A from B {g.AB.mean():.1f}, C from B {g.BC.mean():.1f}; share of older plans in C {g.older.mean():.2f}')
    g = D[(D.side == side) & (D.phase == 'change-over')]; say(f'  change-over (10 steps after a miss or grasp), largest joint step, deg: ' + ', '.join(f'{k} median {g[k + "_max"].median():.1f} max {g[k + "_max"].max():.1f}' for k in 'ABC'))
for side in ('right', 'left'):
    g = G[(G.side == side) & (G.label == 'grasp')]; say(f'\n== {side}: re-closes that held, labelled grasp: {len(g)} in {g.run.nunique()} runs (all found by the detector: {(G.side == side).sum()}); hand {g.need.mean():.0f} mm away at most while open')
    if len(g) < 3: continue
    say('  command towards the place of the later grasp (mm beyond the hand): ' + ', '.join(f'{k} {ci(g[k + "_toward"])}' for k in 'ABC') + f' | B - A {ci(g.B_toward - g.A_toward)}, C - B {ci(g.C_toward - g.B_toward)}')
    say(f'  distance of the command from that place (mm): not moving {g.hold_off.mean():.1f}, ' + ', '.join(f'{k} {g[k + "_off"].mean():.1f}' for k in 'ABC') + f' | B - A {ci(g.B_off - g.A_off)}, C - B {ci(g.C_off - g.B_off)}')
(ME / 'out/compare.txt').write_text('\n'.join(out) + '\n')
