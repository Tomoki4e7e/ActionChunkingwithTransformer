import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_xela as xela  # noqa: E402


class RawStateLogTest(unittest.TestCase):
    def record(self, extra, count=35):
        rng = np.random.default_rng(0)
        frames = [(rng.normal(size=18), rng.normal(size=18), 34000 + rng.normal(size=180)) for _ in range(count)]
        stream, obs = iter(enumerate(frames)), Mock()

        def snapshot(now, *_):
            t, (angles, torque, touch) = next(stream)
            return (float(t), now, np.zeros((240, 320, 3), np.uint8), angles, torque, touch), ''
        obs.snapshot.side_effect = snapshot
        policy = Mock(aac=None)
        policy.step.side_effect = lambda rgb, state, step: (0, np.zeros(216))
        rospy = Mock()
        rospy.is_shutdown.return_value = False
        with TemporaryDirectory() as tmp:
            # A large max-age: the fake image stamps are frame numbers, not clock times.
            args = xela.parse_args(['--ckpt_path', 'a', '--steps', str(count - 29), '--max-age', '1e12',
                                    '--output', tmp] + extra)
            xela.run_steps(rospy, args, policy, obs, None)
            read = {}
            for name in ('inference.csv', 'raw_state.csv'):
                path = Path(tmp) / name
                if path.exists():
                    with path.open() as f:
                        read[name] = list(csv.DictReader(f))
        return frames, read

    def test_raw_rows_reproduce_the_filtered_state(self):
        frames, read = self.record(['--save-inputs'])
        raw, log = read['raw_state.csv'], read['inference.csv']
        self.assertEqual([int(r['step']) for r in raw], [-1] * 29 + list(range(6)))
        values = np.array([[float(r[c]) for c in list(r)[2:]] for r in raw])
        np.testing.assert_array_equal(values, [np.concatenate(f) for f in frames])     # exact, channel order kept
        filters = xela.StateFilter()
        states = [filters.observe(v[:18], v[18:36], v[36:]) for v in values][29:]
        np.testing.assert_array_equal([[float(r[f'observed_{i}']) for i in range(216)] for r in log], states)
        self.assertEqual([r['image_monotonic_s'] for r in raw[29:]], [r['image_monotonic_s'] for r in log])

    def test_not_written_without_save_inputs(self):
        _, read = self.record([])
        self.assertEqual(list(read), ['inference.csv'])


if __name__ == '__main__':
    unittest.main()
