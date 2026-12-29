"""Contact expected from the gripper width in successful demos, and the two shortage thresholds -> contact_width.npz

Expected contact: decreasing (isotonic) curve of the contact against the width over every step of the `fit` demos.
Thresholds from the `stop` + `calib` demos (another day): shortage 5-20 steps after the first close of grasps that hold.
  miss above    99 % quantile over demos of the largest shortage lasting 3 steps
  grasp below   90 % quantile over steps
No robot run is used.  python src/fit_contact_width.py"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from reach_data import CKPT, demos
from rereach import SIDES, ContactModel
from tactile_empty_pattern import checkpoint_pattern
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', type=Path, default=CKPT)
    p.add_argument('--out', type=Path, default=Path('log/jepa_reach/contact_width.npz'))
    a = p.parse_args()
    config = yaml.safe_load(a.ckpt.with_name('config.yaml').read_text())
    std = np.load(a.ckpt.with_name('dataset_stats.npz'))['qpos_std']
    grid = np.linspace(0, .05, 101)
    model = ContactModel.__new__(ContactModel)
    model.std, model.pattern, model.grid, model.table = std, checkpoint_pattern(a.ckpt.parent, config), grid, {}
    data, dropped = demos()
    print({s: sum(d['set'] == s for d in data) for s in ('fit', 'stop', 'calib', 'test')}, 'left out:', len(dropped))
    save = dict(width_grid=grid)
    for side, spec in SIDES.items():
        x, y, last, steps = [], [], [], []
        for d in data:
            touch = model.touch(d['states'])
            d['touch'], d['base'] = touch, touch[:20, spec['touch']].mean(0)
            if d['set'] == 'fit':
                x.append(touch[:, spec['width']])
                y.append(model.strength(touch, d['base'], side))
        model.table[side] = IsotonicRegression(increasing=False, out_of_bounds='clip').fit(
            np.concatenate(x), np.concatenate(y)).predict(grid)
        for d in data:
            if d['set'] in ('stop', 'calib'):
                c = d['first'][side]
                v = model.shortage(d['touch'], d['base'], side)[c + 5:min(c + 21, d['reopen'][side])]
                steps.append(v)
                last.append(np.lib.stride_tricks.sliding_window_view(v, 3).min(1).max())
        miss, grasp = np.quantile(last, .99), np.quantile(np.concatenate(steps), .9)
        save.update({f'{side}_expected': model.table[side], f'{side}_miss_above': max(miss, grasp), f'{side}_grasp_below': grasp})
        print(side, 'expected contact at 0/1/2/5/10/20/30/50 mm', np.interp([0, .001, .002, .005, .01, .02, .03, .05], grid, model.table[side]).round(2),
              f'| miss above {miss:.3f}, grasp below {grasp:.3f}, {len(last)} demos')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **save)
    print('->', a.out)


if __name__ == '__main__':
    main()
