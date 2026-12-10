import csv
from collections import deque
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rt_control_ACT_xela_mask as live
import rt_control_ACT_xela_mask_depth as depth_live


class MaskInputTest(unittest.TestCase):
    def test_union_depth_rgb_preserves_background_and_each_prompted_object(self):
        rgb = np.random.default_rng(4).integers(0, 256, (360, 480, 3), dtype=np.uint8)
        masks = {}
        for i, name in enumerate(live.UNION_IDS):
            region = np.zeros(rgb.shape[:2], np.uint8)
            region[100:130, 40*i:40*i+25] = 255
            masks[name] = region
        raw_depth = np.linspace(-1, 8, 360*480, dtype=np.float32).reshape(360, 480)
        model = Mock()
        model.infer_image.return_value = raw_depth
        mode = depth_live.UNION_DEPTH_RGB
        union = live.compose_image(rgb, masks, mode)
        image = depth_live.DepthInput(model, 1., 6., mode)(rgb, union)
        depth = (np.clip((raw_depth - 1) / 5, 0, 1) * 255).astype(np.uint8)
        z = np.asarray(Image.fromarray(depth).resize(live.INPUT_SIZE, Image.Resampling.NEAREST))
        expected = np.array(Image.fromarray(rgb).resize(live.INPUT_SIZE, Image.Resampling.BILINEAR))
        for region in masks.values():
            fg = np.asarray(Image.fromarray(region).resize(live.INPUT_SIZE, Image.Resampling.NEAREST)) > 0
            expected[fg] = z[fg, None]
        np.testing.assert_array_equal(image, expected)
        del masks['left_gripper']
        with self.assertRaisesRegex(live.TrackingLost, 'left_gripper'):
            live.compose_image(rgb, masks, mode)

    def test_masked_depth_matches_training_resampling(self):
        rng = np.random.default_rng(31)
        rgb = rng.integers(0, 256, (349, 497, 3), dtype=np.uint8)
        masks = {name: rng.integers(0, 2, rgb.shape[:2], dtype=np.uint8) * 255
                 for name in ('sock', 'foot')}
        depth = rng.uniform(-1, 8, rgb.shape[:2]).astype(np.float32)
        model = Mock()
        model.infer_image.return_value = depth
        compose = depth_live.DepthInput(model, 1., 6.)
        tracked = live.compose_image(rgb, masks, 'sock_foot_luma')
        pixels = compose(rgb, tracked)
        bgr = model.infer_image.call_args.args[0]
        np.testing.assert_array_equal(bgr, rgb[..., ::-1])
        self.assertTrue(bgr.flags.c_contiguous)
        self.assertEqual(model.infer_image.call_args.kwargs, {'input_size': 518})
        depth8 = (np.clip((depth - 1.) / 5., 0, 1) * 255).astype(np.uint8)
        for c, name in enumerate(('sock', 'foot')):
            expected = Image.fromarray(np.where(masks[name], depth8, 0))
            np.testing.assert_array_equal(pixels[..., c], expected.resize(live.INPUT_SIZE, Image.Resampling.NEAREST))
        np.testing.assert_array_equal(pixels[..., 2], tracked[..., 2])
        model.infer_image.return_value = np.full(rgb.shape[:2], np.nan)
        with self.assertRaises(ValueError):
            compose(rgb, tracked)
        with self.assertRaises(ValueError):
            depth_live.DepthInput(model, 1., 1.)

    def test_depth_only_when_a_chunk_is_refreshed(self):
        for ensemble in (False, True):
            with self.subTest(ensemble=ensemble), TemporaryDirectory() as tmp:
                args = depth_live.parse_args(['--ckpt_path', 'sample.ckpt', '--output', tmp,
                                              '--steps', '5', '--save-inputs'])
                rgb = np.zeros((240, 320, 3), np.uint8)
                obs, ros, tracker = Mock(), Mock(), Mock()
                stamps = iter(1. + i * .01 for i in range(6))
                obs.snapshot.side_effect = lambda *_: ((next(stamps), 1., rgb, [], [], []), None)
                ros.is_shutdown.side_effect = [False] * 6 + [True]
                tracker.process.return_value = rgb
                depth_input = Mock(return_value=rgb + 1)
                policy = depth_live.DepthMaskChunkPolicy.__new__(depth_live.DepthMaskChunkPolicy)
                policy.image_mode = depth_live.DEPTH_MODE
                policy.pending, policy.chunks = deque(), deque()
                policy.temporal_agg, policy.agg_steps, policy.agg_weight = ensemble, 2, .01
                policy.time, policy.num_queries, policy.length = 0, 5, 2
                policy.amean, policy.astd = np.zeros(216), np.ones(216)
                policy._normalized_chunk = Mock(return_value=np.zeros((5, 216)))
                with patch.object(live.time, 'monotonic', return_value=1.1), patch.object(live.xela, 'StateFilter') as filt:
                    filt.return_value.observe.side_effect = [None] + [np.zeros(216)] * 5
                    live.run_steps(ros, args, policy, obs, None, tracker=tracker, depth_input=depth_input)
                self.assertEqual(tracker.process.call_count, 3)
                self.assertEqual(depth_input.call_count, 3)
                self.assertEqual(policy._normalized_chunk.call_count, 3)
                for call in policy._normalized_chunk.call_args_list:
                    np.testing.assert_array_equal(call.args[0], rgb + 1)
                with (Path(tmp) / 'inference.csv').open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([r['act_query'] for r in rows], ['True', 'False', 'True', 'False', 'True'])
                self.assertEqual(sorted(p.stem for p in (Path(tmp) / 'inputs').glob('*.png')),
                                 ['000000', '000002', '000004'])

    def test_remaining_actions_publish_before_the_next_segmentation(self):
        class ScriptedThread:
            def __init__(self, target=None, args=(), kwargs=None, daemon=None):
                self._target = target
                self._args = args

            def start(self):
                self._alive = True

            def is_alive(self):
                return getattr(self, '_alive', False)

            def join(self, timeout=None):
                if self._target is not None:
                    target, self._target = self._target, None
                    self._alive = False
                    target(*self._args)

        with TemporaryDirectory() as tmp:
            args = depth_live.parse_args(['--ckpt_path', 'sample.ckpt', '--output', tmp, '--steps', '4'])
            rgb = np.zeros((240, 320, 3), np.uint8)
            events = []
            obs, ros, tracker, commands = Mock(), Mock(), Mock(), Mock()
            frames = iter((1. + i * .01, 1., rgb, [], [], []) for i in range(8))
            obs.snapshot.side_effect = lambda *_: (next(frames), None)
            ros.is_shutdown.side_effect = [False] * 4 + [True]
            tracker.process.side_effect = lambda *_: events.append('process') or rgb
            commands.send.side_effect = lambda *_: events.append('send') or [None] * 18
            policy = depth_live.DepthMaskChunkPolicy.__new__(depth_live.DepthMaskChunkPolicy)
            policy.image_mode = depth_live.DEPTH_MODE
            policy.pending, policy.chunks = deque(), deque()
            policy.temporal_agg, policy.agg_steps, policy.agg_weight = False, 1, .01
            policy.time, policy.num_queries, policy.length = 0, 5, 2
            policy.amean, policy.astd = np.zeros(216), np.ones(216)
            policy._normalized_chunk = Mock(return_value=np.zeros((5, 216)))
            with (patch.object(live.threading, 'Thread', ScriptedThread),
                  patch.object(live.time, 'monotonic', return_value=1.1),
                  patch.object(live.xela, 'StateFilter') as filt):
                filt.return_value.observe.return_value = np.zeros(216)
                live.run_steps(ros, args, policy, obs, commands, tracker=tracker,
                               depth_input=Mock(return_value=rgb))
            self.assertEqual(events, ['process', 'send', 'send', 'process', 'send', 'send'])

    def test_expired_depth_discards_query(self):
        with TemporaryDirectory() as tmp:
            args = depth_live.parse_args(['--ckpt_path', 'sample.ckpt', '--output', tmp])
            ros, obs, policy, commands = Mock(), Mock(), Mock(), Mock()
            ros.is_shutdown.side_effect = (False, True)
            obs.snapshot.return_value = ((1., 1., None, [], [], []), None)
            with patch.object(live.xela, 'StateFilter'), patch.object(live.time, 'monotonic',
                                                                      side_effect=[1., 1., 1.1, 1.11, 1.6]):
                live.run_steps(ros, args, policy, obs, commands, tracker=Mock(), depth_input=Mock())
            policy.reset.assert_called_once()
            policy.step.assert_not_called()
            commands.send.assert_not_called()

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
