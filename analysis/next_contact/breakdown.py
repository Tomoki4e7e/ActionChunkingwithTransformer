"""Exploratory breakdown of the next-contact probe for each image-feature source (README, follow-up of 2026-12-23).
  python breakdown.py            reads out/held_out_frames.csv (④), out/off/..., out/dinov2/...
Per source: the pre-registered main numbers (after a miss, pooled), then where the image helps or hurts = pose-only minus image+pose error
of the goal (deg RMS; > 0: the image helps) and image+pose minus pose-only cosine, per episode with 95 % bootstrap intervals, by
situation (ordinary unseen reach / after a miss), hand, and distance to the goal (true |goal - now|); robot images (real misses);
and how close the pose-only goal stays to the training-mean grasp pose."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; rng = np.random.default_rng(0)
SRC = {'④ (main check)': HERE / 'out', 'OFF16K (garment geometry, diagnostic)': HERE / 'out/off', 'DINOv2 ViT-S/14 (general)': HERE / 'out/dinov2'}
IP, PO = 'image+pose (3 seeds)', 'pose only (3 seeds)'


def boot(per):
    per = np.asarray(per, float); per = per[~np.isnan(per)]
    if len(per) < 2: return 'n/a'
    b = [rng.choice(per, len(per)).mean() for _ in range(2000)]
    return '%+.2f [%+.2f, %+.2f] (eps %d)' % (per.mean(), *np.percentile(b, [2.5, 97.5]), len(per))


for tag, d0 in SRC.items():
    f = d0 / 'held_out_frames.csv'
    if not f.is_file(): print(f'== {tag}: missing'); continue
    d = pd.read_csv(f); print(f'\n======== {tag}')
    a, b = d[d.predictor == IP].reset_index(drop=True), d[d.predictor == PO].reset_index(drop=True)
    x = a.assign(err_gain=b.to_next - a.to_next, cos_gain=a.cos - b.cos, sep=a.to_missed - a.to_next, po_mean=b.get('to_mean'), po_next=b.to_next)
    m = x[x.kind == 'after a miss']
    print('main (after a miss, pooled): d(goal,missed)-d(goal,next)', boot(m.groupby('ep').sep.mean()), '| cos', boot(m.groupby('ep').cos.mean()), '| image minus pose-only cos', boot(m.groupby('ep').cos_gain.mean()))
    if 'goal_dist' in x:
        x['dist'] = pd.cut(x.goal_dist, [0, 2, 5, 10, 1e9], labels=['<2 deg', '2-5', '5-10', '>10'])
    for kind in ('ordinary reach', 'after a miss'):
        g = x[x.kind == kind] if kind == 'after a miss' else x[(x.kind == kind) & (x.steps_to_contact <= 20)]
        print(f'  {kind}{" (last 2 s)" if kind != "after a miss" else ""}: image helps error by', boot(g.groupby('ep').err_gain.mean()), '| cos', boot(g.groupby('ep').cos_gain.mean()))
        for side, gs in g.groupby('side'): print(f'     {side}: error', boot(gs.groupby('ep').err_gain.mean()), '| cos', boot(gs.groupby('ep').cos_gain.mean()))
        if 'dist' in x:
            for dist, gd in g.groupby('dist', observed=True): print(f'     distance {dist}: frames {len(gd)}, error', boot(gd.groupby('ep').err_gain.mean()), '| cos', boot(gd.groupby('ep').cos_gain.mean()))
    if 'to_mean' in x:
        for kind in ('ordinary reach', 'after a miss'):
            g = x[x.kind == kind]
            print(f'  pose-only goal vs training-mean grasp pose ({kind}): median distance to the mean {g.po_mean.median():.1f} deg, to the true goal {g.po_next.median():.1f} deg; '
                  f'true goal to the mean {g.goal_to_mean.median():.1f} deg; image+pose goal to the mean {g.to_mean.median():.1f} deg')
    r = d0 / 'real_misses.csv'
    if r.is_file():
        r = pd.read_csv(r); print('  robot images (real empty closes): share of closes moved toward the opening', r.groupby(['predictor', 'side']).cos.apply(lambda c: f'{(c > 0).mean():.2f} (n={len(c)})').to_dict())
