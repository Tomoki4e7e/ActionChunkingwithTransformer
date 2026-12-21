"""The rewind signal as it would run online, per closed hand, and figures. Frames 0.2 s; every threshold from train.
  confirmed   the hand holds (segment.py) with contact >= ON; ON = 1 kcount, or the 1 % quantile of the train closes
  signal A    joint-vs-touch/torque gap > TH for 3 frames, only while the hand is not confirmed
  signal B    closed for WAIT frames and not confirmed; WAIT = slowest confirmation in train + 2 frames
  after the confirmation nothing can fire until the hand opens."""
import numpy as np, pandas as pd
import evaluate as ev
from evaluate import E, HERE, gaps_of, kind, prog
from segment import holds, closes
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = pd.read_csv(HERE / 'closes.csv'); C = lambda e, h: np.linalg.norm(e['touch'][:, 90 * h:90 * h + 90], axis=1)
tr = c[(c.kind == 'train') & (c.label == 'grasp')]
ON1 = float(np.quantile([C(E[r.i], r.h)[r.q + 2:r.q + 8].min() for r in tr.itertuples()], .01)); print('ON from train', round(ON1, 2), 'kcounts'); g = {i: gaps_of(i) for i in range(len(E))}
rows = []
for on in (1., ON1):
    H = {i: holds(E[i], on=on, off=.5) for i in range(len(E))}
    conf = lambda r: (lambda x: int(x[0]) if len(x) else 999)(np.flatnonzero(H[r.i][r.q:r.o, r.h]))
    WAIT = max(conf(r) for r in tr.itertuples() if conf(r) < 999) + 2
    def fire(r, th, use):
        k, run = conf(r), 0
        for f in range(r.o - r.q):
            if f >= k: return -1
            run = run + 1 if g[r.i][r.q + f] > th else 0
            if 'A' in use and run >= 3 or 'B' in use and f >= WAIT: return f
        return -1
    for th_q in (.99,):
        th = float(np.quantile(tr.gap2, th_q))
        for use in ('A', 'B', 'AB'):
            t = c.assign(f=[fire(r, th, use) for r in c.itertuples()]); t['first'] = ~t.duplicated(['i', 'h'])
            for name, q in (('train firm', t[(t.kind == 'train') & (t.label == 'grasp')]), ('normal demos firm', t[(t.kind == 'normal') & (t.label == 'grasp')]), ('retry demos firm', t[(t.kind == 'retry') & (t.label == 'grasp')]), ('robot firm, first close', t[(t.kind == 'real') & (t.label == 'grasp') & t['first']]),
                            ('robot miss, first close', t[(t.kind == 'real') & (t.label == 'empty') & t['first']]), ('robot miss, later closes', t[(t.kind == 'real') & (t.label == 'empty') & ~t['first']]), ('retry demos miss', t[(t.kind == 'retry') & (t.label == 'empty')])):
                rows.append(dict(ON=round(on, 2), WAIT_s=round(.2 * WAIT, 1), signal=use, closes=name, n=len(q), fired=int((q.f >= 0).sum()), open_before_WAIT=int(((q.f < 0) & (q.o - q.q <= WAIT)).sum()), t_med=round(.2 * q.f[q.f >= 0].median(), 1)))
            if on == ON1 and use == 'AB': keep = t
d = pd.DataFrame(rows); d.to_csv(HERE / 'trigger.csv', index=False); print(d.pivot_table(index=['ON', 'WAIT_s', 'signal'], columns='closes', values='fired', aggfunc='first').to_string()); print(d[(d.signal == 'AB')][['ON', 'closes', 'n', 'fired', 'open_before_WAIT', 't_med']].to_string())
m = keep[(keep.label == 'empty') & (keep.kind == 'retry')]; print(m[['run', 'h', 'q', 'o', 'f', 'p_at', 'p_low', 'p_again']].round(2).to_string()); print('contact of these, 0.4-1.6 s', [round(float(np.median(C(E[r.i], r.h)[r.q + 2:min(r.o, r.q + 8)])), 2) for r in m.itertuples()])
first = keep[(keep.kind == 'real') & keep['first'] & (keep.label == 'empty')]; print('first real misses with an opening and a later firm close:', int(first.regrasp.sum()))

pick = [next(i for i in range(len(E)) if kind[i] == 'normal'), next(i for i in range(len(E)) if E[i]['name'].startswith('2026-12-03-09-45-40')), next(i for i in range(len(E)) if E[i]['name'].startswith('2026-12-03-11-42-53')), next(i for i in range(len(E)) if E[i]['name'] == 'eval_off16kr2bin_missL_10cm_02'), next(i for i in range(len(E)) if E[i]['name'] == 'eval_off16kbin_normal_7.5cm_01')]
title = ['held-out demo, no miss', 'human retry (test demo)', 'human retry (test demo)', 'robot, left hand never catches the sock', 'robot, both hands hold']
fig, ax = plt.subplots(2, 5, figsize=(17, 5.2), sharex='col', sharey='row')
for a, i, tt in zip(ax.T, pick, title):
    n = H[i].sum(1); x = np.arange(len(n)) * .2; tot = np.array([n[k] + np.clip(prog('rank_all', i, min(n[k], 2))[k], 0, 1) * .98 for k in range(len(n))])
    a[0].plot(x, tot, color='#257de0', lw=1.8); a[0].set_title(tt + '\n' + E[i]['name'].replace('eval_', '')[:32], fontsize=8.5)
    for h, col, l in ((0, '#257de0', 'left'), (1, '#f47230', 'right')): a[1].plot(x, C(E[i], h), color=col, lw=1.5, label=l)
    for r in keep[(keep.i == i) & (keep.label == 'empty')].itertuples(): [q.axvline(.2 * r.q, color='#191919', ls='--', lw=.9) for q in a]
    a[1].set_xlabel('s'); [(q.grid(alpha=.25), q.spines[['top', 'right']].set_visible(False)) for q in a]
ax[0, 0].set_ylabel('progress = hands holding\n+ progress in the stage'); ax[1, 0].set_ylabel('contact (10³ counts)'); ax[1, 0].legend(frameon=False, fontsize=8); ax[0, 0].set_ylim(0, 3.1); fig.text(.5, .005, 'dashed line = close on nothing', ha='center', fontsize=8.5)
plt.tight_layout(rect=(0, .02, 1, 1)); plt.savefig(HERE / 'fig_progress.png', dpi=140)
