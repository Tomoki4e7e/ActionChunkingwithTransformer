"""Checks of src/intent_target_act.py (⑭) before training. -> out/intent_target_check.txt, out/intent_target_examples.png
1 same random start, observation and every non-gripper target as the unpatched dataset (with ④'s tactile augmentation on)
2 gripper targets = the intent, values only 0 / 0.05 m (finger half), and the intent leads the observed width
3 counts of closings / openings found, onset lead over the 25 mm crossing, on the 100 training demos"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src')]
import utils, intent_target_act as I
from tactile_empty_pattern import EmptyPattern
DATA = str(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb')
out = []
pat = EmptyPattern(ROOT / 'log/tactile_empty_pattern/both.npz')
stats = utils.get_norm_stats(DATA, pat)
kw = dict(norm_stats=stats, mode='train', action_horizon=50, tactile_aug=utils.TactileAugmentConfig() if hasattr(utils, 'TactileAugmentConfig') else True, empty_pattern=pat)
plain = utils.EpisodicDataset(DATA, ['camera_right'], **kw)
plain_items = []
for i in range(0, 100, 7):
    np.random.seed(1000 + i); plain_items.append(plain[i])
I.patch_dataset()
patched = utils.EpisodicDataset(DATA, ['camera_right'], **kw)
ch = [7, 8, 16, 17]; other = [c for c in range(216) if c not in ch]; ok = True; changed = 0
for k, i in enumerate(range(0, 100, 7)):
    np.random.seed(1000 + i); a = plain_items[k]; b = patched[i]
    same = all(np.array_equal(a[j].numpy(), b[j].numpy()) for j in (0, 1, 3)) and np.array_equal(a[2].numpy()[:, other], b[2].numpy()[:, other])
    ok &= same
    n = int((~b[3]).sum()); g = b[2].numpy()[:n][:, ch] * stats['action_std'][ch] + stats['action_mean'][ch]
    ok &= bool(np.all(np.isclose(g[:, [0, 2]], 0, atol=1e-5) | np.isclose(g[:, [0, 2]], .05, atol=1e-5)))
    ok &= bool(np.allclose(g[:, [1, 3]], g[:, [0, 2]] / 2, atol=1e-5))
    changed += int(not np.allclose(a[2].numpy()[:n][:, ch], b[2].numpy()[:n][:, ch]))
out.append(f'1+2 {len(plain_items)} samples: images, observation, padding, arm/torque/tactile targets identical to the unpatched dataset; '
           f'gripper targets only 0 / 0.05 (finger half): {ok}; samples whose gripper targets differ from the observed widths: {changed}')
J, L = patched.joints, patched.lengths; leads, n_c, n_o, mism = [], 0, 0, 0
for i, n in enumerate(L):
    for w in (7, 16):
        x = np.asarray(J[i, :n, w]); on = I.onsets(x); v = patched.intent[i, :n, 0 if w == 7 else 2]
        for t, kind in on:
            cross = t + int(np.argmax((x[t:] < .025) if kind == 'close' else (x[t:] > .025)))
            leads.append(cross - t); n_c += kind == 'close'; n_o += kind == 'open'
        mism += int(((v < .025) != (x < .025)).sum())
tot = sum(int(n) for n in L) * 2
out.append(f'3 training demos: {n_c} closings, {n_o} openings; onset leads the 25 mm crossing by median {np.median(leads):.0f} steps '
           f'(min {min(leads)}, max {max(leads)}); intent and observed width (25 mm) disagree on {mism} of {tot} steps ({100 * mism / tot:.2f} %)')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=False)
for a_, i in zip(ax, (0, 40, 80)):
    n = L[i]; t = np.arange(n)
    for w, col, k in ((7, '#3b6fb6', 0), (16, '#c2563a', 2)):
        a_.plot(t, J[i, :n, w] * 1e3, color=col, lw=1.2, label=f'{"left" if w == 7 else "right"} observed width')
        a_.step(t, patched.intent[i, :n, k] * 1e3, where='post', color=col, lw=1, ls='--', label=f'{"left" if w == 7 else "right"} intent target')
    a_.set_ylabel('mm'); a_.set_title(f'training demo {i}', fontsize=9)
ax[0].legend(fontsize=7, ncol=2); ax[-1].set_xlabel('step (10 Hz)'); fig.tight_layout(); fig.savefig(HERE / 'out/intent_target_examples.png', dpi=110)
txt = '\n'.join(out); print(txt); (HERE / 'out/intent_target_check.txt').write_text(txt + '\n')
assert ok
