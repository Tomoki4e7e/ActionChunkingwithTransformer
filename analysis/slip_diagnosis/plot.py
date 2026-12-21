"""Figures of the slip diagnosis: fig1_overview.png, fig2_slips.png, fig3_stepmetrics.png."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import ARM, CACHE, HERE, PRE, TAC, WIDTH, ensemble, observed, rms_deg, sigma_demo
from detect import contact

BLUE, ORANGE, INK, GREY = '#2a78d6', '#eb6834', '#0b0b0b', '#898781'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': .6,
                     'axes.edgecolor': '#b5b4ae', 'text.color': INK, 'axes.titlesize': 8.5, 'lines.linewidth': 1.8, 'legend.frameon': False})
m = pd.read_csv(HERE / 'metrics.csv', keep_default_na=False, na_values=[''])
series, x = np.load(HERE / 'series.npz'), np.arange(-40, 60)
mid = m[m.kind == 'slip_mid'].reset_index(drop=True)
short = lambda r: r.replace('eval_', '').replace('ss16kbin_base_policy_trial', 'SS16K run').replace('off16kbin', 'OFF16K run')

# fig 1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
rng = np.random.default_rng(0)
kinds = ['null', 'slip_mid', 'slip_end', 'synthetic', 'early']
names = ['no slip\n(control)', 'slip\nmid-pull', 'slip near\nthe end', 'synthetic\nslip', 'empty close\n(positive\ncontrol)']
for i, k in enumerate(kinds):
    g = m[m.kind == k]
    for dx, c, col, lab in ((-.17, 'same_raw10', BLUE, 'raw chunk'), (.17, 'same_cmd', ORANGE, 'ensembled command')):
        ax[0].scatter(i + dx + rng.uniform(-.07, .07, len(g)), g[c], s=13, color=col, alpha=.55, lw=0, label=lab if i == 0 else None)
        ax[0].plot([i + dx - .13, i + dx + .13], [g[c].median()] * 2, color=INK, lw=2)
    ax[2].scatter(i + rng.uniform(-.1, .1, len(g)), g.same_travel_ratio.clip(-.5, 2), s=13, color=BLUE, alpha=.55, lw=0)
    ax[2].plot([i - .2, i + .2], [g.same_travel_ratio.median()] * 2, color=INK, lw=2)
for a in (ax[0], ax[2]):
    a.set_xticks(range(5), names); a.grid(axis='x', visible=False)
ax[0].set_ylabel('deg (RMS over 7 joints)'); ax[0].legend(loc='upper left'); ax[0].set_title('Arm change caused by the tactile change (slipped side; bar = median)')
ax[2].axhline(1, color=GREY, lw=1); ax[2].set_ylim(-.5, 2); ax[2].set_ylabel('1 = same planned travel, 0 = stops, < 0 = reverses')
ax[2].set_title('Planned arm travel, relative to "still holding"')
for i, col, lab in ((1, BLUE, 'raw chunk, 1 s ahead'), (3, ORANGE, 'ensembled command')):
    Y = np.stack([series[f'{r.run}|slip_mid|{r.side}|same'][i] for r in mid.itertuples()])
    ax[1].plot(x, np.nanmedian(Y, 0), color=col, label=lab)
    ax[1].fill_between(x, *np.nanquantile(Y, [.25, .75], 0), color=col, alpha=.15, lw=0)
ax[1].axvline(0, color=INK, lw=1, ls='--'); ax[1].set_xlim(-10, 44); ax[1].set_xlabel('steps after slip onset (10 steps = 1 s)'); ax[1].set_ylabel('deg'); ax[1].legend(loc='upper left')
ax[1].set_title('Mid-pull slips (n = 9): median and quartiles')
plt.tight_layout(); plt.savefig(HERE / 'fig1_overview.png', dpi=160); plt.close()

# fig 2 and 3
sigma = sigma_demo()
f2, a2 = plt.subplots(9, 3, figsize=(13, 16), sharex=True); f3, a3 = plt.subplots(9, 3, figsize=(13, 16), sharex=True)
for i, r in enumerate(mid.itertuples()):
    S = observed(r.run)[[f'observed_{j}' for j in range(216)]].to_numpy(); z = np.load(CACHE / f'{r.run}__actual.npz')
    chunk, cmd = z['chunk'].astype(float), None
    cmd = ensemble(chunk, S)[0]
    ts = np.arange(r.t0 - 40, min(r.t0 + 60, len(S))); u = ts - r.t0; s, w, a = r.side, WIDTH[r.side], ARM[r.side]
    y = series[f'{r.run}|slip_mid|{s}|same'][:, :len(u)]
    a2[i, 0].plot(u, contact(S, s)[0][ts] / 1000, color=INK); a2[i, 0].set_ylabel(f'{short(r.run)}\n{"left" if s == "L" else "right"} hand', fontsize=7.5); a2[i, 0].set_ylim(0)
    a2[i, 1].plot(u, y[1], color=BLUE, label='raw chunk, 1 s ahead'); a2[i, 1].plot(u, y[3], color=ORANGE, label='ensembled command'); a2[i, 1].set_ylim(0, 10)
    a2[i, 2].plot(u, 1000 * chunk[ts][:, :10, w].max(1), color=BLUE, label='raw chunk, widest within 1 s'); a2[i, 2].plot(u, 1000 * cmd[ts, w], color=ORANGE, label='ensembled command')
    a2[i, 2].axhline(35, color=GREY, lw=1); a2[i, 2].set_ylim(-2, 56)
    prev = np.r_[np.nan, rms_deg((chunk[1:, :-1][..., a] - chunk[:-1, 1:][..., a]).reshape(len(chunk) - 1, -1))]
    e = (z['sensor'][:-10, 9][:, TAC[s].start - 18:TAC[s].stop - 18].astype(float) - z['seen'][10:, TAC[s]]) / sigma[9, TAC[s].start - 18:TAC[s].stop - 18]
    res = np.r_[np.full(10, np.nan), np.sqrt((e ** 2).mean(1))]
    a3[i, 0].plot(u, prev[ts], color=BLUE); a3[i, 1].plot(u, rms_deg(chunk[ts, 0][:, a] - cmd[ts][:, a]), color=BLUE); a3[i, 2].plot(u, res[ts], color=BLUE)
    a3[i, 0].set_ylabel(a2[i, 0].get_ylabel(), fontsize=7.5)
    for q in (*a2[i], *a3[i]):
        q.axvline(0, color=INK, lw=1, ls='--')
        if r.closed_after < 60: q.axvspan(r.closed_after, 60, color='#e6e5e0', alpha=.7, lw=0)
for q, t in zip(a2[0], ('Contact without the empty-close pattern (10³ counts)', 'Arm change against "still holding" (deg RMS)', 'Gripper width (mm); grey line = reopening threshold')): q.set_title(t)
for q, t in zip(a3[0], ('(a) arm: new chunk vs previous chunk (deg RMS)', '(b) arm: raw first action vs ensembled command (deg RMS)', '(c) tactile prediction error, 1 s ahead (1 = demo level)')): q.set_title(t)
a2[0, 1].legend(loc='upper left'); a2[1, 2].legend(loc='upper left')
for A in (a2, a3):
    for q in A[-1]: q.set_xlabel('steps after slip onset (grey: gripper opened in the recording)', fontsize=7)
f2.tight_layout(); f2.savefig(HERE / 'fig2_slips.png', dpi=130); f3.tight_layout(); f3.savefig(HERE / 'fig3_stepmetrics.png', dpi=130)
