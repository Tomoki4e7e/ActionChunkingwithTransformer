"""fig1_stages.png, fig2_sweep.png, fig3_robot_vs_rollout.png and the sensitivity to the back-off threshold."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import ARM, COL, HERE, recorded, rms
BLUE, ORANGE, INK, GREY = '#257de0', '#f47230', '#191919', '#898781'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK, 'axes.titlesize': 10, 'legend.frameon': False})
d = pd.read_csv(HERE / 'results.csv'); c = d[d.loop == 'closed']; dep = c[c.config == 'w1_f10']
print('success (open, back >= x, re-close) and any-direction shift >= 3 deg, deployed')
for loop in ('closed', 'open'):
    for (m, s), g in d[(d.config == 'w1_f10') & (d.loop == loop)].groupby(['mode', 'side']):
        done = (g.open >= 0) & (g.reclose >= 0)
        print(loop, m, s, len(g), {x: int((done & (g.back >= x)).sum()) for x in (.1, .3, .5)}, 'shift>=3:', int((done & (g['shift'] >= 3)).sum()), 'ref dist', round(g.ref_dist.median(), 1), 'opens', g.opens.median())
print(c[c['mode'] != 'ctrl'].groupby(['mode', 'config'], sort=False).success.agg(['sum', 'size']).unstack(0).to_string())

fig, ax = plt.subplots(figsize=(8.5, 3.9)); names = ['opens', 'arm goes back\n(>= 30 % of 1.5 s)', 'closes again', 'all three']
sets = [('miss', 'synthetic miss (n = 45)', BLUE), ('real', 'recorded real miss (n = 25)', ORANGE), ('ctrl', 'firm grasp, control (n = 45)', '#b5b4ae')]
for i, (m, lab, col) in enumerate(sets):
    g = dep[dep['mode'] == m]; v = [100 * x.mean() for x in (g.open >= 0, g.back >= .3, g.reclose >= 0, g.success)]
    b = ax.bar(np.arange(4) + .27 * (i - 1), v, .25, color=col, label=lab)
    ax.bar_label(b, [f'{x:.0f}' for x in v], padding=2, fontsize=8)
ax.set_xticks(range(4), names); ax.set_ylabel('% of scenes'); ax.set_ylim(0, 125); ax.legend(loc='upper right', ncol=3, fontsize=8); ax.set_title('Pseudo closed loop, deployed setting (weight 1, fade 10), within 10 s', loc='left')
plt.tight_layout(); plt.savefig(HERE / 'fig1_stages.png', dpi=160); plt.close()

W, F = (.1, .3, 1, 3), (1, 5, 10, 20, 30)
fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
for a, (t, m, f, fmt, cmap) in zip(ax, (('Success, synthetic miss (%)', 'miss', lambda g: 100 * g.success.mean(), '.0f', 'Blues'), ('Success, real miss (%)', 'real', lambda g: 100 * g.success.mean(), '.0f', 'Blues'),
                                  ('False opening, control (%)', 'ctrl', lambda g: 100 * (g.open >= 0).mean(), '.0f', 'Oranges'), ('Largest arm step, misses (deg)', None, lambda g: g.jump.max(), '.1f', 'Oranges'))):
    base = c[c['mode'] != 'ctrl'] if m is None else c[c['mode'] == m]
    Z = np.array([[f(base[base.config == f'w{w:g}_f{q}']) for q in F] for w in W])
    a.imshow(Z, cmap=cmap, vmin=0, vmax=100 if m else 14, aspect='auto')
    for i in range(4):
        for j in range(5): a.text(j, i, format(Z[i, j], fmt), ha='center', va='center', color='white' if Z[i, j] > (60 if m else 9) else INK, weight='bold' if (i, j) == (2, 2) else None)
    a.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, fill=False, ec=INK, lw=2)); a.set_xticks(range(5), F); a.set_yticks(range(4), W); a.set_xlabel('fade (steps)'); a.set_title(t, loc='left')
ax[0].set_ylabel('gripper weight'); plt.tight_layout(); plt.savefig(HERE / 'fig2_sweep.png', dpi=150); plt.close()

robot = pd.read_csv(HERE / 'robot.csv'); fig, ax = plt.subplots(2, 5, figsize=(15, 5), sharex=True, sharey='row')
parts = [np.load(f) for f in sorted((HERE / 'out').glob('group*.npz'))]
for a, r in zip(ax.T, robot.itertuples()):
    for z in parts:
        for i, (run, side, k, mode) in enumerate(z['scenes']):
            if (run, side) == (r.run, r.side):
                j, k, S, m = list(z['configs']).index('w1_f10'), int(k), recorded(run), ARM[side]
                a[0].plot(1000 * S[k:k + 100, {'L': 7, 'R': 16}[side]], color=INK, lw=1.6, label='robot'); a[0].plot(1000 * z['grips'][0, i, j, :, COL[side]], color=ORANGE, lw=1.6, label='pseudo closed loop')
                a[1].plot(rms(S[k:k + 100, m] - S[k, m]), color=INK, lw=1.6); a[1].plot(rms(z['closed'][i, j][:, m] - S[k, m]), color=ORANGE, lw=1.6)
    a[0].set_title(f"{r.run.replace('off16k', '').replace('bin_missL', '')} {'left' if r.side == 'L' else 'right'}", fontsize=9); a[1].set_xlabel('steps after the empty close')
ax[0, 0].set_ylabel('gripper width (mm)'); ax[1, 0].set_ylabel('arm: distance from\nthe missed pose (deg RMS)'); ax[0, 0].legend(loc='upper center', bbox_to_anchor=(.5, 1.45), ncol=2, fontsize=8)
plt.tight_layout(); plt.savefig(HERE / 'fig3_robot_vs_rollout.png', dpi=140)
