"""Where does the arm plan go after the slip? Per episode and arm, over onset+5 .. end of the valid window:
  back     projection (deg RMS-equivalent) of the slip-induced change of the planned pose 1 s ahead (chunk index 10) and at
           the chunk end on the unit direction from the current pose to that arm's pose at its last close (the grasp pose)
  advance  the same projection of the whole planned travel (chunk end - current pose): < 0 = the plan moves further away
           from the grasp pose, i.e. keeps pulling; for the slip input and for the reference input
Also: div_peak = largest arm divergence between consecutive chunks in the 10 steps after t0 over the median of the 30 before;
      deployed / plain ensemble reopening of the slipped hand.
  python analysis/slip_diagnosis/direction.py -> direction.csv
"""
from multiprocessing import Pool
from types import SimpleNamespace
import numpy as np
import pandas as pd
from analyze import ARM, CACHE, HERE, WIDTH, observed, rms_deg

def one(row):
    d = observed(row.run)
    S = d[[f'observed_{i}' for i in range(18)]].to_numpy()
    kind = row.kind
    test, ref = ('actual', 'held') if kind.startswith('slip') else ({'null': 'null', 'synthetic': 'lost', 'early': 'early'}[kind] + row.side, 'actual')
    zt, zr = (np.load(CACHE / f'{row.run}__{v}.npz')['chunk'] for v in (test, ref))
    end = row.t0 + int(row.valid)
    ts = np.arange(row.t0 + 5, max(end, row.t0 + 6))
    out = dict(run=row.run, kind=kind, side=row.side)
    for who, s in (('same', row.side), ('other', 'R' if row.side == 'L' else 'L')):
        a, w = ARM[s], WIDTH[s]
        closed = np.flatnonzero((S[1:row.t0 + 1, w] < .010) & (S[:row.t0, w] >= .010))
        grasp = S[closed[-1] + 1, a] if len(closed) else S[row.t0, a]
        to = grasp - S[ts][:, a]
        n = to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-6)
        deg = lambda x: float(np.rad2deg((x * n).sum(1) / np.sqrt(7)).mean())
        out[f'{who}_dist'] = rms_deg(to).mean()
        out[f'{who}_back10'], out[f'{who}_back49'] = deg(zt[ts, 10][:, a] - zr[ts, 10][:, a]), deg(zt[ts, 49][:, a] - zr[ts, 49][:, a])
        out[f'{who}_adv_test'], out[f'{who}_adv_ref'] = deg(zt[ts, 49][:, a] - S[ts][:, a]), deg(zr[ts, 49][:, a] - S[ts][:, a])
        div = np.r_[np.nan, rms_deg((zt[1:, :-1, a] - zt[:-1, 1:, a]).reshape(len(zt) - 1, -1))]
        out[f'{who}_div_ratio'] = div[row.t0:row.t0 + 10].max() / np.median(div[row.t0 - 30:row.t0])
    return out

if __name__ == '__main__':
    m = pd.read_csv(HERE / 'metrics.csv', keep_default_na=False, na_values=[''])      # the kind 'null' is not a missing value
    m = m[~m.kind.str.endswith('_tq')]
    with Pool(8) as pool:
        d = pd.DataFrame(pool.map(one, [SimpleNamespace(**r) for r in m.to_dict('records')], chunksize=8))
    d.to_csv(HERE / 'direction.csv', index=False, float_format='%.4g')
    pd.set_option('display.width', 260, 'display.max_columns', 60)
    x = m.merge(d, on=['run', 'kind', 'side'])
    s = x[x.kind.str.startswith('slip')].copy(); s['run'] = s.run.str.replace('eval_', '').str.replace('base_policy_trial', 'bpt')
    print(s[['run','kind','side','t0','valid','before','same_raw0','same_raw10','same_rawmax','same_cmd','same_rawmax_first','same_raw10_first','same_cmd_first','same_travel_ratio','same_opens_head','same_opens_ref','same_cmd_open_first','same_cmd_open_ref_first','same_div_ratio','same_dist','same_back10','same_back49','same_adv_test','same_adv_ref']].rename(columns=lambda c: c.replace('same_','')).round(2).to_string())
    print(s[['run','kind','side','other_raw0','other_raw10','other_rawmax','other_cmd','other_raw10_first','other_cmd_first','other_travel_ratio','other_opens_head','other_opens_ref','other_div_ratio','other_dist','other_back10','other_back49','other_adv_test','other_adv_ref']].rename(columns=lambda c: c.replace('other_','')).round(2).to_string())
    c = [f'{w}_{k}' for w in ('same','other') for k in ('raw10','cmd','div_ratio','dist','back10','back49','adv_test','adv_ref')]
    print(x.groupby(['kind','side'])[c].median().round(2).to_string())
    print(x[x.kind=='null'].groupby('side')[['same_raw0','same_raw10','same_rawmax','same_cmd','same_travel_ratio']].quantile([.75,.9,.95]).round(2).to_string())
    print(x.groupby(['kind','side'])[['same_cmd_open_first','same_cmd_open_ref_first']].agg(lambda v: (v >= 0).mean()).round(2))
