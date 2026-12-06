import unittest

import numpy as np

from scripts.evaluate_rgb_reacquisition import global_fallback
from scripts.evaluate_tapvid_memory import reacquire


class TestGlobalReacquisition(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.frame = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        self.patch = rng.integers(0, 256, size=(13, 13), dtype=np.uint8)
        self.frame[170:183, 200:213] = self.patch
        self.last = np.array([28, 28])

    def test_recovers_a_unique_match_outside_local_crop(self):
        self.assertIsNone(reacquire(self.frame, self.patch, self.last, 8))
        np.testing.assert_array_equal(global_fallback(self.frame, self.patch, self.last, 8), [206, 176])

    def test_does_not_accept_ambiguous_match(self):
        self.frame[95:108, 100:113] = self.patch
        self.assertIsNone(global_fallback(self.frame, self.patch, self.last, 8))

    def test_only_runs_on_scheduled_lost_frames_and_outside_crop(self):
        for age in (0, 7, 9):
            self.assertIsNone(global_fallback(self.frame, self.patch, self.last, age))
        self.assertIsNone(global_fallback(self.frame, self.patch, [195, 150], 8))


if __name__ == "__main__":
    unittest.main()
