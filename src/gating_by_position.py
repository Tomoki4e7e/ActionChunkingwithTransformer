"""gating_eval summaries split by sock position (and by split).

Reads one or more per_frame.csv files written by gating_eval.py, takes the sock position from the
episode name ("..._sock_12.5cm"), and runs gating_eval.summarize on each (split, position) group,
so the numbers are defined exactly as in summary.csv. Adds:
  dec_per_onset      decisions / onsets: how many premature "close" frames per grasp
  veto_first_lo/hi   95% interval of veto_first from an episode-level bootstrap (--boot draws)
Positions can be pooled with --bins, e.g. --bins near:5,7.5 far:10,12.5,15

  python src/gating_by_position.py output/gating_eval/bypos_1211_{test,eval,train}/per_frame.csv \\
      --out output/gating_eval/bypos_1211/by_position.csv
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gating_eval import CLOSED_MM, OPEN_MM, summarize  # noqa: E402

NUMERIC = ('onset', 'frame', 'rel', 'observed_mm', 'base_mm', 'img_first_mm', 'img_back_mm', 'img_onset_mm',
           'state_first_mm', 'img_first_arm_deg', 'state_first_arm_deg')


def load(path):
    split = re.sub(r'^.*_', '', Path(path).parent.name)  # bypos_1211_test -> test
    rows = []
    with open(path) as stream:
        for r in csv.DictReader(stream):
            for k in NUMERIC:
                r[k] = float(r[k])
            m = re.search(r'_([0-9.]+)cm', r['episode'])
            r['pos'] = m.group(1) if m else 'unknown'
            r['split'] = split
            rows.append(r)
    return rows


def boot_veto(rows, draws, rng):
    """Episode-level bootstrap of veto_first (both grippers) for one checkpoint."""
    by_ep = {}
    for r in rows:
        if r['base_mm'] < CLOSED_MM and r['observed_mm'] > OPEN_MM:
            by_ep.setdefault(r['episode'], []).append(r['img_first_mm'] >= CLOSED_MM)
    eps = list({r['episode'] for r in rows})
    if not eps or not by_ep:
        return '', ''
    stats = []
    for _ in range(draws):
        pick = rng.choice(len(eps), len(eps))
        vals = [v for i in pick for v in by_ep.get(eps[i], [])]
        if vals:
            stats.append(np.mean(vals))
    return round(float(np.percentile(stats, 2.5)), 3), round(float(np.percentile(stats, 97.5)), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('per_frame', nargs='+')
    parser.add_argument('--bins', nargs='*', default=[], help='name:pos,pos ... (default: one group per position)')
    parser.add_argument('--pool_splits', action='store_true', help='Also report all splits together')
    parser.add_argument('--trigger_gap', type=int, default=10)
    parser.add_argument('--boot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    rows = [r for p in args.per_frame for r in load(p)]
    bins = {name: set(v.split(',')) for name, v in (b.split(':') for b in args.bins)}
    group = (lambda pos: next((n for n, s in bins.items() if pos in s), None)) if bins else (lambda pos: pos)
    splits = sorted({r['split'] for r in rows}) + (['all'] if args.pool_splits else [])
    rng = np.random.default_rng(args.seed)
    out = []
    for split in splits:
        part = [r for r in rows if split in ('all', r['split'])]
        groups = sorted({group(r['pos']) for r in part} - {None}, key=lambda g: (len(g), g))
        for g in groups:
            sub = [r for r in part if group(r['pos']) == g]
            episodes = len({r['episode'] for r in sub})
            for s in summarize(sub, args.trigger_gap):
                s = {'split': split, 'pos': g, 'episodes': episodes, **s}
                s['dec_per_onset'] = round(s['decisions'] / s['onsets'], 2) if s['onsets'] else ''
                if s['gripper'] == 'both':
                    mine = [r for r in sub if r['checkpoint'] == s['checkpoint']]
                    s['veto_first_lo'], s['veto_first_hi'] = boot_veto(mine, args.boot, rng)
                out.append(s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for s in out for k in s))
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out)
    print(f'Wrote {args.out} ({len(out)} rows)')


if __name__ == '__main__':
    main()
