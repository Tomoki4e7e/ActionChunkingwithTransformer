import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_xela_mask as live


class MaskInputTest(unittest.TestCase):
    def test_modes_and_reordered_sam_objects(self):
        rgb = np.zeros((240, 320, 3), np.uint8)
        rgb[:] = (255, 0, 0)
        sock = torch.zeros(1, 240, 320)
        sock[:, 1:3] = 1
        foot = torch.zeros_like(sock)
        foot[:, 7:9] = 1
        for mode in live.MASK_MODES:
            with self.subTest(mode=mode):
                two = mode != 'sock_only'
                ids = [2, 1] if two else [1]
                logits = torch.stack([foot, sock] if two else [sock])
                predictor = Mock()
                predictor.add_new_points.return_value = (0, ids, logits)
                predictor.track.return_value = (ids, logits)
                tracker = live.MaskTracker(predictor, mode, lambda bgr, name: ([(2, 2)], [1]), .2)
                for _ in range(2):
                    pixels = tracker.process(rgb)
                    np.testing.assert_array_equal(pixels[..., 0], sock[0].numpy()*255)
                    np.testing.assert_array_equal(pixels[..., 1], foot[0].numpy()*255 if two else 0)
                    np.testing.assert_array_equal(pixels[..., 2], 76 if mode == 'sock_foot_luma' else 0)
                self.assertEqual(predictor.add_new_points.call_count, len(ids))
                np.testing.assert_array_equal(predictor.track.call_args.args[0], rgb[..., ::-1])
                predictor.track.return_value = (ids, torch.zeros_like(logits))
                with self.assertRaises(live.TrackingLost):
                    tracker.process(rgb)

    def test_expired_or_lost_observation_discards_actions(self):
        for error in ('segmentation delay', 'inference delay', 'missing mask'):
            with self.subTest(error=error), TemporaryDirectory() as tmp:
                args = live.parse_args(['--ckpt_path', 'sample.ckpt', '--output', tmp, '--steps', '1'])
                zero = np.zeros(18)
                image = np.zeros((240, 320, 3), np.uint8)
                obs = Mock()
                obs.snapshot.return_value = ((1., 1., image, zero, zero, np.zeros(180)), None)
                ros = Mock()
                ros.is_shutdown.side_effect = (False, True)
                policy, tracker, commands = Mock(), Mock(), Mock()
                policy.step.return_value = (1, np.zeros(216))
                tracker.process.return_value = image
                if error == 'missing mask':
                    tracker.process.side_effect = live.TrackingLost('empty sock')
                times = [1., 1., 1.6] if error == 'segmentation delay' else [1., 1., 1.1, 1.6]
                with patch.object(live.time, 'monotonic', side_effect=times), patch.object(live.xela, 'StateFilter') as filt:
                    filt.return_value.observe.return_value = np.zeros(216)
                    if error == 'missing mask':
                        with self.assertRaises(live.TrackingLost):
                            live.run_steps(ros, args, policy, obs, commands, tracker=tracker)
                    else:
                        live.run_steps(ros, args, policy, obs, commands, tracker=tracker)
                policy.reset.assert_called_once()
                self.assertEqual(policy.step.called, error == 'inference delay')
                commands.send.assert_not_called()
                with (Path(tmp) / 'inference.csv').open() as file:
                    self.assertFalse(list(csv.DictReader(file)))
