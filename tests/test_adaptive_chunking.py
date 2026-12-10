import json
import math
import sys
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aac_inference import AACInference, resolve_aac
from adaptive_chunking import (AACConfig, COMMAND_INDICES, JointGroup, compute_joint_action_entropy,
                               joint_motion_magnitude, select_adaptive_horizon, select_entropy_horizon,
                               select_motion_horizon)
import rt_control_ACT_xela as live
import rt_control_ACT_xela_mask as mask


class AdaptiveChunkingTest(TestCase):
    def test_grouped_gaussian_entropy(self):
        eps = 1e-6
        groups = (JointGroup('arm', (0, 1)), JointGroup('finger', (2,)))
        data = torch.zeros(4, 2, 3)
        constant = compute_joint_action_entropy(data, groups, eps)
        expected = 1.5 * math.log(2 * math.pi * math.e * eps)
        torch.testing.assert_close(constant, constant.new_full((2,), expected))
        data[:, 1] = torch.tensor([[-1, -1, 4], [-1, 1, -4], [1, -1, 4], [1, 1, -4]])
        ent = compute_joint_action_entropy(data, groups, eps)
        self.assertGreater(ent[1], constant[1])
        self.assertAlmostEqual(ent[1].item(), 1.5 * math.log(2 * math.pi * math.e)
                               + math.log(4 / 3 + eps) + .5 * math.log(64 / 3 + eps))

    def test_prefix_jump_and_bounds(self):
        for seq, expected in (([0.], 1), ([0., 8., 8.], 1), ([0., 0., 8.], 2),
                              ([-1., -2., -3., 10.], 3)):
            a = torch.tensor(seq)
            mean = a.cumsum(0) / torch.arange(1, len(a) + 1)
            self.assertEqual(select_entropy_horizon(mean, 1, len(a)), expected)
        self.assertEqual(select_entropy_horizon(torch.tensor([1., 9., 8.]), 2, 3), 2)

    def test_motion_uses_command_indices_and_strict_crossing(self):
        cfg = AACConfig.from_settings(4, dict(motion_alpha=2.))
        nominal = torch.zeros(4, 216)
        nominal[:, 7] = torch.arange(4.)
        nominal[:, 16] = torch.arange(4.)
        nominal[:, [8, 17]] = 500
        nominal[:, 18:] = 500
        ref = torch.zeros(216)
        m = joint_motion_magnitude(nominal, ref, cfg.motion_groups)
        self.assertEqual(m.tolist(), [0, 2, 4, 6])
        self.assertEqual(select_motion_horizon(m, 2), 3)
        self.assertEqual(select_motion_horizon(m, 6), 4)
        result = select_adaptive_horizon(torch.zeros(20, 4, 216), nominal, ref, cfg)
        self.assertEqual((result['h_entropy'], result['h_motion'], result['h_star']), (2, 3, 3))
        self.assertEqual(result['joint_indices'], list(COMMAND_INDICES))

    def test_settings(self):
        args = live.parse_args(['--ckpt_path', 'foo', '--temporal-agg', '--aac-entropy-only'])
        self.assertEqual(resolve_aac({}, args, 1, True), ('off', None))
        with self.assertRaises(ValueError):
            resolve_aac(dict(enabled=True), args, 4, True)
        with self.assertRaises(ValueError):
            AACConfig.from_settings(4, {})
        for options in (dict(entropy_groups=[dict(name='mimic', indices=[8])]),
                        dict(fallback_h=0), dict(max_chunk_size=7), dict(covariance_eps=float('nan'))):
            with self.assertRaises(ValueError):
                AACConfig.from_settings(4, dict(use_motion_constraint=False, **options))
        with self.assertWarns(UserWarning):
            AACConfig.from_settings(4, dict(num_samples=5, use_motion_constraint=False))
        mode, cfg = resolve_aac(dict(shadow=True), args, 1, True)
        self.assertEqual((mode, cfg.min_chunk_size, cfg.max_chunk_size), ('shadow', 1, 1))

    def test_fallback_and_bad_nominal(self):
        policy = Mock()
        policy.predict_chunk.return_value = torch.ones(1, 4, 216)
        policy.sample_action_chunks.return_value = torch.full((20, 4, 216), float('nan'))
        cfg = AACConfig.from_settings(4, dict(use_motion_constraint=False, fallback_h=3))
        with TemporaryDirectory() as tmp:
            planner = AACInference('adaptive', cfg, Path(tmp), 'episode')
            args = (policy, torch.zeros(1, 216), None, torch.zeros(216), 8, 1)
            with self.assertWarns(UserWarning):
                raw, length = planner.query(*args)
            np.testing.assert_array_equal(raw, np.ones((4, 216)))
            self.assertEqual(length, 3)
            policy.predict_chunk.return_value.fill_(float('nan'))
            with self.assertRaises(ValueError):
                planner.query(*args)
            planner.close()
            event = json.loads((Path(tmp) / 'aac.jsonl').read_text().splitlines()[1])
            self.assertIn('fallback_reason', event)
            self.assertEqual(event['timestep'], 8)

    def test_shadow_preserves_fixed_and_temporal_actions_while_worker_is_busy(self):
        nominal = torch.arange(4.)[:, None].expand(4, 216)
        for temporal in (False, True):
            with self.subTest(temporal=temporal), TemporaryDirectory() as tmp:
                release = Event()
                cfg = AACConfig.from_settings(4, dict(use_motion_constraint=False, collapse_threshold=0.))
                planner = AACInference('shadow', cfg, Path(tmp), 'recorded')
                def candidates(*args):
                    if not release.wait(timeout=5):
                        raise RuntimeError('Shadow worker blocked the control loop')
                    return nominal.repeat(20, 1, 1)
                def make_policy(aac):
                    policy = live.ChunkPolicy.__new__(live.ChunkPolicy)
                    policy.aac, policy.temporal_agg = aac, temporal
                    policy.pending, policy.chunks = deque(), deque()
                    policy.length = policy.num_queries = 4
                    policy.agg_steps, policy.agg_weight, policy.time = 1, .01, 0
                    policy.amean, policy.astd = np.zeros(216), np.ones(216)
                    policy.device = 'cpu'
                    policy._policy_inputs = lambda frame, state: (torch.tensor(state)[None], None)
                    policy.model = Mock()
                    policy.model.sample_action_chunks.side_effect = candidates
                    policy.model.predict_chunk.side_effect = lambda q, im: (nominal + q[0, 0])[None]
                    policy._normalized_chunk = lambda frame, state: nominal.numpy() + state[0]
                    return policy
                baseline, shadow = make_policy(None), make_policy(planner)
                try:
                    for t in range(6):
                        state = np.full(216, float(t), np.float32)
                        expected = baseline.step(None, state, t)
                        actual = shadow.step(None, state, t)
                        self.assertEqual(actual[0], expected[0])
                        np.testing.assert_array_equal(actual[1], expected[1])
                finally:
                    release.set()
                    planner.close()
                events = [json.loads(line) for line in (Path(tmp) / 'aac.jsonl').read_text().splitlines()]
                self.assertEqual(sum(e['event'] == 'replan' for e in events), 1)
                self.assertEqual(sum(e['event'] == 'shadow_busy' for e in events), 5 if temporal else 1)

    def test_adaptive_mask_loop_reobserves_after_each_selected_prefix(self):
        policy = live.ChunkPolicy.__new__(live.ChunkPolicy)
        policy.aac, policy.pending, policy.chunks = Mock(mode='adaptive'), deque(), deque()
        policy.image_mode, policy.temporal_agg = 'rgb', False
        policy.amean, policy.astd = np.zeros(216), np.ones(216)
        policy.length = 1
        observations = []

        def query(pixels, state, t):
            self.assertEqual(int(pixels[0, 0, 0]), t)
            self.assertEqual(state[-1], t)
            observations.append(t)
            return np.full((5, 216), t) + np.arange(5)[:, None], {0: 2, 2: 3, 5: 1}[t]

        policy._query = query
        with TemporaryDirectory() as tmp:
            args = mask.parse_args(['--ckpt_path', 'foo', '--steps', '6', '--output', tmp])
            ros, obs, tracker, commands = Mock(), Mock(), Mock(), Mock()
            ros.is_shutdown.return_value = False
            obs.snapshot.side_effect = [((1 + t * .01, 1., np.full((2, 2, 3), t, np.uint8),
                                          np.full(216, t), [], []), None) for t in range(6)]
            tracker.process.side_effect = lambda im: im
            commands.send.side_effect = lambda q: q
            with (patch.object(mask.xela, 'StateFilter') as filt,
                  patch.object(mask.time, 'monotonic', return_value=1.1)):
                filt.return_value.observe.side_effect = lambda angles, *_: angles
                mask.run_steps(ros, args, policy, obs, commands, tracker=tracker)
            self.assertEqual(observations, [0, 2, 5])
            self.assertEqual(tracker.process.call_count, 3)
            self.assertEqual(filt.return_value.observe.call_count, 6)
            self.assertEqual([call.args[0][0] for call in commands.send.call_args_list], list(range(6)))
