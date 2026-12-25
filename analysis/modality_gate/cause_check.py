"""Cause checks of the closing problem (README "B" section, items i-iii). Evaluation only.
  python cause_check.py <ckpt> <name>       -> out/cause_<name>.txt (+ csv)
(i)  plan width (steps 0-4, mm) at robot closes and unseen-demo closes when one input is changed
(ii) arm pose / image offset / closing speed at the close: robot vs demos (model independent; printed once per call)
(iii) intent label from the training demos' widths (model independent)"""
import itertools, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_act      # noqa: F401
from eval_act import G
E, R, real_episodes = G.E, G.R, G.real_episodes
from evaluate import WORK, PX, DATA
from regrasp_reach_eval import demo_episodes
LIMIT = int(os.environ['SMOKE_LIMIT']) if os.environ.get('SMOKE_LIMIT') else None
WID = {'L': 7, 'R': 16}; ARMS = {'L': slice(0, 7), 'R': slice(9, 16)}; H = {'L': 0, 'R': 1}
out_lines = []


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out_lines.append(s)


def closes():
    """(src, name, side, c, S, img) for robot first closes (ctrl+real scenes) and unseen-demo first closes."""
    seen = set()
    for run, side, c, mode in R.scenes()[:LIMIT]:
        if mode == 'miss' or (run, side) in seen: continue
        seen.add((run, side)); e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')))
        yield dict(src='robot_' + ('firm' if mode == 'ctrl' else 'miss'), name=run, side=side, c=c, S=e['S'].astype(np.float64), img=e['img'])
    for sp in ('test', 'eval'):
        for e in itertools.islice(demo_episodes(DATA, sp), LIMIT):
            S = e['S'].astype(np.float64)
            for side in 'LR':
                cl = np.flatnonzero(S[:, WID[side]] < .010)
                if len(cl) and cl[0] >= 15 and cl[0] + 15 < len(S):
                    yield dict(src='demo', name=e['name'], side=side, c=int(cl[0]), S=S, img=e['img'])


def swaps(p, name):
    rows = []
    for d in closes():
        S, c, side, w = d['S'], d['c'], d['side'], WID[d['side']]; tac = R.TAC[side]
        base = S[c].copy(); img = d['img'](c)
        var = {'base': (base, img)}
        for lab, v in (('width_open', .05), ('width_half', .025), ('width_closed', 0.)):
            x = base.copy(); x[w] = v; x[w + 1] = v / 2; var[lab] = (x, img)
        var['image_c-10'] = (base, d['img'](c - 10)); var['image_c+5'] = (base, d['img'](c + 5))
        x = base.copy(); x[tac] = S[:5, tac].mean(0); var['touch_open'] = (x, img)
        x = base.copy(); x[tac] = S[c + 10, tac]; var['touch_c+10'] = (x, img)
        x = base.copy(); x[ARMS[side]] = S[c - 10, ARMS[side]]; var['arm_c-10'] = (x, img)
        names = list(var); ch = p(np.stack([var[k][0] for k in names]).astype(np.float32), [var[k][1] for k in names], None)
        for k, chunk in zip(names, ch):
            rows.append(dict(src=d['src'], name=d['name'], side=side, var=k, w0=chunk[0, w] * 1e3, w04=chunk[:5, w].mean() * 1e3, obs=S[c, w] * 1e3))
    t = pd.DataFrame(rows); t.to_csv(HERE / f'out/cause_{name}_swaps.csv', index=False, float_format='%.4g')
    say(f'(i) {name}: planned width, mean of steps 0-4 (mm), median over closes; [share with step 0 > 35 mm]')
    a = t.pivot_table(index='var', columns='src', values='w04', aggfunc='median').round(1)
    b = t.assign(o=t.w0 > 35).pivot_table(index='var', columns='src', values='o', aggfunc='mean').round(2)
    say(a.join(b, rsuffix=' >35').reindex(['base', 'width_open', 'width_half', 'width_closed', 'image_c-10', 'image_c+5', 'touch_open', 'touch_c+10', 'arm_c-10']).to_string())
    say('n closes:', t[t['var'] == 'base'].groupby('src').size().to_dict(), ' observed width at c (mm, median):', t[t['var'] == 'base'].groupby('src').obs.median().round(1).to_dict())


def where():
    """(ii) pose, image offset and closing speed at the close."""
    tr = []
    for e in demo_episodes(DATA, 'train'):
        S = e['S']; g = np.load(WORK / 'feat' / f"demo_train__{e['name']}.npz")['geom']
        for side in 'LR':
            cl = np.flatnonzero(S[:, WID[side]] < .010)
            if len(cl) and cl[0] >= 15: tr.append(dict(side=side, pose=S[cl[0], ARMS[side]], off=g[cl[0], 4 + 2 * H[side]:6 + 2 * H[side]] * PX, speed=closing_steps(S[:, WID[side]], cl[0])))
    rows = []
    for d in closes():
        S, c, side = d['S'], d['c'], d['side']
        nm = d['name']
        f = WORK / 'feat' / ('real__eval_' + nm + '.npz' if d['src'] != 'demo' else ('demo_test__' if (WORK / 'feat' / ('demo_test__' + nm + '.npz')).is_file() else 'demo_eval__') + nm + '.npz')
        g = np.load(f)['geom'] if f.is_file() else None
        poses = np.stack([r['pose'] for r in tr if r['side'] == side])
        nn = np.rad2deg(np.sqrt(((poses - S[c, ARMS[side]]) ** 2).mean(1))).min()
        off = g[c, 4 + 2 * H[side]:6 + 2 * H[side]] * PX if g is not None else [np.nan, np.nan]
        tac = R.TAC[side]; base = S[:5, tac].mean(0); full = np.linalg.norm(S[c + 10, tac] - base)
        mag = np.array([np.linalg.norm(S[c + k, tac] - base) for k in range(-5, 11)]); up = np.flatnonzero(mag >= .5 * full)
        rows.append(dict(src=d['src'], side=side, nn_deg=nn, off_x=off[0], off_y=off[1], close_steps=closing_steps(S[:, WID[side]], c), touch_half_at=int(up[0]) - 5 if len(up) else np.nan))
    t = pd.DataFrame(rows); trd = pd.DataFrame([dict(side=r['side'], off_x=r['off'][0], off_y=r['off'][1], close_steps=r['speed']) for r in tr])
    say('(ii) at the close: nearest training-demo close pose (rms deg over 7 joints), image offset opening-gripper (px), steps from 45 mm to 10 mm, step (rel. to c) where the touch reaches half of its change at c+10')
    say(t.groupby(['src', 'side'])[['nn_deg', 'off_x', 'off_y', 'close_steps', 'touch_half_at']].median().round(1).to_string())
    say('training demos:', trd.groupby('side')[['off_x', 'off_y', 'close_steps']].median().round(1).to_string())


def closing_steps(w, c):
    above = np.flatnonzero(w[:c + 1] > .045)
    return c - above[-1] if len(above) else np.nan


def intent():
    """(iii) onsets of closing / opening motions in the training demos' widths."""
    rows = []
    for e in demo_episodes(DATA, 'train'):
        S = e['S']
        for side in 'LR':
            w = S[:, WID[side]]; dw = np.diff(w)
            for kind, sign in (('close', -1), ('open', 1)):
                cross = np.flatnonzero((sign * (w[1:] - .025) > 0) & (sign * (w[:-1] - .025) <= 0)) + 1
                for x in cross:
                    t = x - 1
                    while t > 0 and sign * dw[t - 1] > .0005 and x - t < 40: t -= 1     # back to where the width stopped moving
                    start_w = w[t]; lead25 = x - t
                    after = np.flatnonzero(sign * (w[x:] - (.010 if sign < 0 else .040)) > 0)
                    lead2 = lead25 + int(after[0]) if len(after) else np.nan
                    ok = (x - t < 40) and ((start_w > .040) if sign < 0 else (start_w < .010))
                    rows.append(dict(kind=kind, side=side, ep=e['name'], ok=ok, lead25=lead25, lead_end=lead2, start_mm=start_w * 1e3))
    t = pd.DataFrame(rows); t.to_csv(HERE / 'out/cause_intent.csv', index=False, float_format='%.4g')
    say('(iii) training demos: width crossings of 25 mm; onset = last step before it where the width moved < 0.5 mm/step')
    say(t.groupby('kind').agg(n=('ok', 'size'), clean=('ok', 'sum'), lead25_med=('lead25', 'median'), lead25_p10=('lead25', lambda x: x.quantile(.1)), lead25_p90=('lead25', lambda x: x.quantile(.9)),
                              lead_end_med=('lead_end', 'median'), start_mm_med=('start_mm', 'median')).round(1).to_string())
    say('(lead_end: onset to 10 mm for closing, to 40 mm for opening)')


def main():
    torch.set_num_threads(3); ck, name = Path(sys.argv[1]).resolve(), sys.argv[2]; start = time.time()
    swaps(E.Policy(ck), name)
    if len(sys.argv) > 3 and sys.argv[3] == 'all':
        where(); intent()
    say(f'{round(time.time() - start)} s')
    open(HERE / f'out/cause_{name}.txt', 'w').write('\n'.join(out_lines) + '\n')


if __name__ == '__main__':
    main()
