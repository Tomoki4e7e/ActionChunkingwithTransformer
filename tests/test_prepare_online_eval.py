from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prepare_online_eval import Frames, load_run


def write_run(folder, steps, size=(320, 240), images=True):
    folder.mkdir()
    (folder / 'inputs').mkdir()
    with (folder / 'inference.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'image_monotonic_s', 'chunk_offset', 'published'] +
                        [f'observed_{i}' for i in range(216)] + [f'predicted_{i}' for i in range(216)])
        for step in steps:
            writer.writerow([step, 0.0, 0, False] + [step + i / 1000 for i in range(216)] + [0.0] * 216)
            if images:
                Image.fromarray(np.full((size[1], size[0], 3), step, np.uint8)).save(folder / 'inputs' / f'{step:06d}.png')


class LoadRunTest(unittest.TestCase):
    def test_states_and_images_line_up_by_step(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'act_xela_x'
            write_run(folder, [0, 1, 2, 5])
            steps, images, states = load_run(folder)
            self.assertEqual(steps, [0, 1, 2, 5])
            self.assertEqual(images.shape, (4, 240, 320, 3))
            self.assertTrue((images[3] == 5).all())
            self.assertAlmostEqual(float(states[3, 7]), 5.007, places=4)
            self.assertEqual(Frames(images)(3).shape, (960, 1280, 3))

    def test_missing_inputs_and_wrong_size_are_rejected(self):
        with TemporaryDirectory() as tmp:
            write_run(Path(tmp) / 'a', [0, 1], images=False)
            with self.assertRaises(FileNotFoundError):
                load_run(Path(tmp) / 'a')
            write_run(Path(tmp) / 'b', [0, 1], size=(640, 480))
            with self.assertRaises(ValueError):
                load_run(Path(tmp) / 'b')


if __name__ == '__main__':
    unittest.main()
