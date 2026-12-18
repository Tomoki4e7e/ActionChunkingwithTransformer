from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from imitate_episodes import host_history


class HostHistoryTest(unittest.TestCase):
    def test_values_and_order_are_kept_and_only_new_rows_change(self):
        rows = [{'loss': torch.tensor(float(i)), 'l1': torch.tensor(i + .5)} for i in range(5)]
        history = list(rows)
        host_history(history, 2)
        self.assertIs(history[1], rows[1])
        for i in range(2, 5):
            self.assertIsInstance(history[i]['loss'], np.floating)
            self.assertEqual((history[i]['loss'].item(), history[i]['l1'].item()), (float(i), i + .5))
        host_history(history, 5)        # nothing new
        self.assertEqual(len(history), 5)


if __name__ == '__main__':
    unittest.main()
