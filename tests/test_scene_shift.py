from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scene_shift import ARMS, SceneShift, SceneShiftConfig, parse_scene_shift, split_arms
from utils import EpisodicDataset, get_norm_stats

H, W = 48, 64
D = 18
OPEN, CLOSED = 0.05, 0.0


def write_fit(path, K_left=None, K_right=None):
    rng = np.random.RandomState(0)
    static = np.zeros((H, W), bool)
    static[40:, 20:44] = True                       # robot body at the bottom centre
    np.savez(path, K_left=K_left if K_left is not None else rng.randn(7, 2),
             K_right=K_right if K_right is not None else rng.randn(7, 2), static_robot=static,
             body_plate=np.full((H, W, 3), 200, np.uint8), close_threshold=np.array(0.035),
             suggested_shift=np.array([3.0, 6.0]), image_shape=np.array([H, W]))
    return static


def states(T=60, left_close=20, right_close=40):
    s = np.zeros((T, D))
    s[:, 7] = np.where(np.arange(T) >= left_close, CLOSED, OPEN)
    s[:, 16] = np.where(np.arange(T) >= right_close, CLOSED, OPEN)
    s[:, :7] = np.arange(T)[:, None] * 0.01
    s[:, 9:16] = -np.arange(T)[:, None] * 0.01
    return s


def scene():
    """Garment 10x10 at rows 20-29, body above it to the top border, right arm overlapping the garment."""
    image = np.full((H, W, 3), 100, np.uint8)
    masks = {k: np.zeros((H, W), bool) for k in ('garment', 'body', 'robot', 'gripper')}
    masks['garment'][20:30, 27:37] = True
    masks['body'][0:20, 29:35] = True
    masks['robot'][40:, 20:44] = True               # static body
    masks['robot'][24:28, 50:64] = True             # right arm
    masks['gripper'][24:28, 34:50] = True           # right gripper, over the garment's right edge
    masks['garment'] &= ~masks['gripper']
    masks['robot'][10:14, 0:12] = True              # left arm
    masks['gripper'][10:14, 12:20] = True
    image[masks['garment']] = (10, 10, 10)
    image[masks['body']] = (230, 200, 180)
    image[masks['robot']] = (250, 250, 250)
    image[masks['gripper']] = (240, 240, 0)
    return image, masks


class SceneShiftTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.fit = Path(self.tmp.name) / 'fit.npz'
        self.static = write_fit(self.fit)
        self.shift = SceneShift(SceneShiftConfig(fit=str(self.fit), p=1.0, margin=0))

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_and_suggested_range(self):
        self.assertEqual(parse_scene_shift('default'), SceneShiftConfig())
        config = parse_scene_shift('p=0.3,dx=2,min_lead=5')
        self.assertEqual((config.p, config.dx, config.dy, config.min_lead), (0.3, 2.0, -1.0, 5))
        self.assertEqual(self.shift.range, (3.0, 6.0))
        with self.assertRaises(ValueError):
            parse_scene_shift('sock=1')

    def test_plan_phases(self):
        s = states()
        shift, holding, free = self.shift.plan(s, 5)
        self.assertEqual(holding, [])
        self.assertEqual(free, {'left': 15, 'right': 35})
        self.assertTrue(np.all(np.abs(shift) <= [3.0, 6.0]))
        self.assertEqual(self.shift.plan(s, 25)[1:], (['left'], {'right': 15}))
        self.assertIsNone(self.shift.plan(s, 15))       # left closes in 5 frames < min_lead
        self.assertIsNone(self.shift.plan(s, 45))       # both hold: nothing left to reach
        never = states(right_close=1000)
        self.assertIsNone(self.shift.plan(never, 25))   # the right gripper never closes again
        off = SceneShift(SceneShiftConfig(fit=str(self.fit), p=0.0))
        self.assertIsNone(off.plan(s, 5))

    def test_relabel(self):
        s = states()
        start, shift = 25, np.array([2.0, -4.0])
        observed, actions = s[start], s[start + 1:start + 31]
        new_obs, new_act = self.shift.relabel(observed, actions, shift, ['left'], {'right': 15})
        dl, dr = self.shift.K['left'] @ shift, self.shift.K['right'] @ shift
        np.testing.assert_allclose(new_obs[0:7] - observed[0:7], dl)          # holding arm moves with the scene
        np.testing.assert_allclose(new_act[:, 0:7] - actions[:, 0:7], np.tile(dl, (30, 1)))
        np.testing.assert_allclose(new_obs[9:16], observed[9:16])             # free arm stays where it is now
        ramp = np.minimum(1, np.arange(1, 31) / 15)
        np.testing.assert_allclose(new_act[:, 9:16] - actions[:, 9:16], ramp[:, None] * dr)
        np.testing.assert_allclose(new_act[14, 9:16] - actions[14, 9:16], dr)  # full change at the close frame
        for i in (7, 8, 16, 17):                                               # grippers etc. unchanged
            np.testing.assert_array_equal(new_act[:, i], actions[:, i])
        self.assertIsNot(new_obs, observed)

    def test_split_arms(self):
        _, masks = scene()
        arms = split_arms(masks['robot'] & ~self.static, masks['gripper'])
        self.assertTrue(arms['left'][12, 5] and arms['left'][12, 15])
        self.assertTrue(arms['right'][25, 40] and arms['right'][25, 60])
        self.assertFalse((arms['left'] & arms['right']).any())

    def test_edit_moves_scene_keeps_free_arm(self):
        image, masks = scene()
        out, new = self.shift.edit(image, masks, np.array([0.0, -5.0]), holding=[])
        free = masks['robot'] & ~self.static | masks['gripper']
        np.testing.assert_array_equal(out[free], image[free])                  # free arms untouched, in front
        np.testing.assert_array_equal(new['garment'], np.roll(masks['garment'], -5, axis=0) & ~free)
        self.assertTrue(new['body'][0:15, 29:35].all())                         # body moved up with the garment
        np.testing.assert_array_equal(out[15:20, 27:34], 10)                    # garment drawn at its new place
        self.assertTrue(np.all(out[25:30, 27:34] != 10))                        # uncovered: no garment left
        np.testing.assert_array_equal(new['gripper'], masks['gripper'])
        self.assertFalse(new['robot'][20:25, 27:34].any())

    def test_edit_carries_holding_arm(self):
        image, masks = scene()
        out, new = self.shift.edit(image, masks, np.array([0.0, 4.0]), holding=['left'])
        self.assertTrue(new['gripper'][14:18, 12:20].all())                     # left gripper moved down 4
        self.assertFalse(new['gripper'][10:14, 12:20].any())
        self.assertTrue((out[14:18, 12:20] == (240, 240, 0)).all())
        self.assertTrue(new['gripper'][24:28, 34:50].all())                     # right (free) gripper stays
        np.testing.assert_array_equal(new['robot'] & self.static, masks['robot'] & self.static)

    def test_dataset_applies_shift_and_relabel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, masks = scene()
            s = states()
            for mode in ('train', 'test'):
                (root / mode).mkdir()
                np.save(root / mode / 'robot_states.npy', s[None].astype(np.float32))
                np.save(root / mode / 'camera.npy', np.broadcast_to(image, (1, len(s), *image.shape)).copy())
                np.save(root / mode / 'episode_end.npy', np.array([len(s)]))
            for region, suffix in (('garment', 'sock'), ('body', 'foot'), ('robot', 'robot'), ('gripper', 'gripper')):
                packed = np.packbits(masks[region], axis=-1)
                np.save(root / 'train' / f'camera_{suffix}.packbits.npy',
                        np.broadcast_to(packed, (1, len(s), *packed.shape)).copy())
            write_fit(root / 'scene_shift_fit.npz', K_left=np.ones((7, 2)), K_right=np.ones((7, 2)))
            stats = get_norm_stats(root)
            shift = SceneShift(SceneShiftConfig(p=1.0), root)
            dataset = EpisodicDataset(root, ['camera'], stats, 'train', action_horizon=10, scene_shift=shift)
            changed = 0
            for _ in range(40):
                np.random.seed(_)
                images, qpos, actions, is_pad = dataset[0]
                np.random.seed(_)
                start = np.random.randint(len(s) - 1)
                plan = shift.plan(s, start)
                if plan is None:
                    continue
                changed += 1
                raw = actions[~is_pad].numpy() * stats['action_std'] + stats['action_mean']
                _, expected = shift.relabel(s[start], s[start + 1:start + 11], *plan)
                np.testing.assert_allclose(raw, expected[:len(raw)], atol=1e-4)
            self.assertGreater(changed, 5)
            self.assertIsNone(EpisodicDataset(root, ['camera'], stats, 'test', scene_shift=shift).scene_shift)


if __name__ == '__main__':
    unittest.main()
