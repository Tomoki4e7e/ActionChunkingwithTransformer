"""README 3: does the picture help to choose among older plans? Unseen demos (`test` set), first reaches only -> out/validate.txt, validate.csv
At every 2nd step t: the chunks ACT made at s < t, their error under the JEPA, and the hand position they command for t against the demo's.
  correct    pictures of the demo itself
  other_now  the picture at t from another trial of the same day (closest arm pose, other sock position), the pictures at s kept
  other_all  the pictures at s and t both from that trial: consistent with each other, wrong sock position for these plans
  command    no picture: planned joints against the executed ones from s to t (same normalisation, from the calib demos)
  equal      no selection: older plans share rho equally"""
import sys
from pathlib import Path
ME = Path(__file__).resolve().parent; R = ME.parents[1]
sys.path[:0] = [str(R / 'src'), str(R / 'analysis/real_1224/ensemble_cause')]
import os; os.chdir(R)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import pos                                              # forward kinematics, mm
from jepa_reach import Jepa, normalise
from reach_data import CKPT, demos, reach
from rereach import SIDES, mix_weights
from train_jepa_reach import OUT, act_plans, load_images
import torch
RHO, rng = .3, np.random.default_rng(0)
cm = lambda d: d['name'].rsplit('_', 1)[1]
hand = lambda q, side: pos(q, side[0].upper())


def command_error(d, side, pairs):
    arm, o = SIDES[side]['arm'], d['offset']
    return np.array([np.sqrt(((d['plans'][s - o][:t - s, arm] - d['states'][s + 1:t + 1, arm]) ** 2).mean()) for s, t in pairs])


def donors(d, side, pool):
    """For every step t of the reach: the demo of the same day with another sock position whose hand comes closest to the hand
    at t -> (hand distance (T,), rows of its frames closest to every step of d (T, T))"""
    a, b = reach(d['first'], side); arm = SIDES[side]['arm']; p = hand(d['states'][a:b + 1, arm], side); best, rows = np.full(len(p), np.inf), np.zeros((len(p), len(p)), int)
    for e in pool:
        if cm(e) == cm(d) or e['name'][:10] != d['name'][:10]: continue
        u, v = reach(e['first'], side); D = np.linalg.norm(p[:, None] - hand(e['states'][u:v + 1, arm], side)[None], axis=-1); k = D.argmin(1); gap = D.min(1)
        better = gap < best; best[better] = gap[better]; rows[better] = e['row'] + u - e['offset'] + k
    return best, rows


def errors(jepa, d, side, pairs, bank, context, target):
    o, out = d['offset'], []
    for k in range(0, len(pairs), 512):
        part = pairs[k:k + 512]; q = d['states'][:, :18]; s, t = np.array(part).T
        out.append(jepa.error(jepa.predict(bank[context[k:k + 512]].float(), q[s], [d['plans'][x - o, :y - x] for x, y in part]), bank[target[k:k + 512]].float(), q[t], side).cpu().numpy())
    return np.concatenate(out)


def main():
    file, tag = (Path(sys.argv[1]), '_' + Path(sys.argv[1]).stem) if len(sys.argv) > 1 else (OUT, ''); jepa = Jepa(file, 'cuda:0'); H = jepa.predictor.horizon
    pool = load_images(demos()[0]); data = [d for d in pool if d['set'] in ('calib', 'test')]; act_plans(data, CKPT, 'cuda:0'); bank, n = [], 0
    for d in pool: bank.append(torch.cat([jepa.encode(x).half() for x in np.array_split(d['images'], 4)])); d['row'] = n; n += len(d['images']); d.pop('images')
    bank = torch.cat(bank)
    cal = {side: [[] for _ in range(H)] for side in SIDES}
    for d in data:
        if d['set'] != 'calib': continue
        for side in SIDES:
            a, b = reach(d['first'], side); pairs = [(s, t) for t in range(a + 1, b + 1) for s in range(max(a, t - H), t)]
            for (s, t), e in zip(pairs, command_error(d, side, pairs)): cal[side][t - s - 1].append(e)
    cal = {side: {n: np.array([np.quantile(np.concatenate(v[max(0, h - 2):h + 3]), p) for h in range(H)]) for n, p in (('q50', .5), ('q90', .9), ('q99', .99))} for side, v in cal.items()}
    test, rows, cand = [d for d in data if d['set'] == 'test'], [], []
    for d in test:
        for side in SIDES:
            gaps, other = donors(d, side, pool); a, b = reach(d['first'], side); o = d['offset']; arm = SIDES[side]['arm']
            if not np.isfinite(gaps).all(): continue            # 12-04 and 12-07 have one sock position only
            pairs = [(s, t) for t in range(a + 5, b, 2) for s in range(max(a, t - H), t)]
            i, j = np.array(pairs).T - a; own = d['row'] + a - o
            run = lambda x, y: errors(jepa, d, side, pairs, bank, x, y)
            raw = dict(correct=run(own + i, own + j), other_now=run(own + i, other[j, j]), other_all=run(other[j, i], other[j, j]), command=command_error(d, side, pairs))
            P = pd.DataFrame(pairs, columns=['s', 't']); h = (P.t - P.s).to_numpy()
            plan = np.stack([d['plans'][s - o][t - s, arm] for s, t in pairs]); truth = d['states'][P.t + 1][:, arm]
            P['miss'] = np.linalg.norm(hand(plan, side) - hand(truth, side), axis=1)
            for k, v in raw.items(): P[k], P[k + '_no'] = normalise(v, h, side, cal if k == 'command' else jepa.calibration)
            for t, g in P.groupby('t'):
                i, now = g.index.to_numpy(), d['plans'][t - o][0, arm]; goal = hand(d['states'][t + 1, arm], side)
                off = lambda q: float(np.linalg.norm(hand(q, side) - goal))
                r = dict(demo=d['name'], day=d['name'][:10], side=side, t=t, left=b - t, gap=gaps[t - a], hold=off(d['states'][t, arm]), newest=off(now))
                w = np.exp(.01 * np.r_[h[i], 0]); r['A'] = off((w / w.sum()) @ np.vstack([plan[i], now]))
                w, m = mix_weights(np.zeros(len(i)), RHO); r['equal'] = off(m * now + w @ plan[i])
                for k in raw:
                    x = np.where(g[k + '_no'], np.nan, g[k]); w, m = mix_weights(x, RHO)
                    r[k], r[k + '_m'], r[k + '_rej'] = off(m * now + w @ plan[i]), 1 - m, g[k + '_no'].mean()
                    if len(i) >= 8:
                        score = raw[k][i] / (cal if k == 'command' else jepa.calibration)[side]['q50'][h[i] - 1]
                        r[k + '_rank'] = spearmanr(score, g.miss)[0]; r[k + '_low'] = g.miss.to_numpy()[np.argsort(score)[:len(i) // 4]].mean()
                        if k == 'correct': base = score
                        r[k + '_same'] = spearmanr(score, base)[0]
                if len(i) >= 8: r['age_rank'] = spearmanr(h[i], g.miss)[0]; r['any'] = g.miss.mean(); r['age_low'] = g.miss.to_numpy()[np.argsort(h[i])[:len(i) // 4]].mean()
                rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(ME / f'out/validate{tag}.csv', index=False, float_format='%.4g'); out = []
    say = lambda s: (print(s), out.append(s))
    def ci(x):      # mean over demos, bootstrap over demos
        x = x.dropna().to_numpy(); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]; return f'{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]'
    for side in ('right', 'left'):
        for nm, q in (('whole reach', D.side == side), ('last 25 steps', (D.side == side) & (D.left <= 25)), ('last 25 steps, other trial within 15 mm', (D.side == side) & (D.left <= 25) & (D.gap < 15)), ('whole reach, other trial within 15 mm', (D.side == side) & (D.gap < 15))):
            g = D[q].groupby('demo').mean(numeric_only=True)
            if len(g) < 3: say(f'\n== {side}, {nm}: only {len(g)} demos'); continue
            say(f'\n== {side}, {nm}: {len(g)} demos, {q.sum()} steps; other trial: hand {g.gap.mean():.0f} mm away')
            say('  hand position error of the command (mm): ' + ', '.join(f'{k} {g[k].mean():.2f}' for k in ('hold', 'A', 'newest', 'equal', 'correct', 'other_now', 'other_all', 'command')))
            for x, y in (('correct', 'newest'), ('correct', 'other_now'), ('correct', 'other_all'), ('correct', 'command'), ('correct', 'equal')): say(f'    {x} - {y}: {ci(g[x] - g[y])} mm')
            say('  share given to older plans / rejected: ' + ', '.join(f'{k} {g[k + "_m"].mean():.2f} / {g[k + "_rej"].mean():.2f}' for k in raw))
            say('  rank correlation of the plan score with the true plan error: ' + ', '.join(f'{k} {ci(g[k + "_rank"])}' for k in raw) + f', age {ci(g.age_rank)}')
            say('  true error (mm) of the best-scored quarter: ' + ', '.join(f'{k} {g[k + "_low"].mean():.2f}' for k in raw) + f', youngest {g.age_low.mean():.2f}, all {g["any"].mean():.2f}')
            say('  rank correlation of the scores with those of the correct pictures: ' + ', '.join(f'{k} {ci(g[k + "_same"])}' for k in raw if k != 'correct'))
            for x in ('other_all', 'command'): say(f'    best quarter, correct - {x}: {ci(g.correct_low - g[x + "_low"])} mm; rank, correct - {x}: {ci(g.correct_rank - g[x + "_rank"])}')
    (ME / f'out/validate{tag}.txt').write_text('\n'.join(out) + '\n')


if __name__ == '__main__': main()
