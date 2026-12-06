import unittest

import numpy as np

from scripts.evaluate_comotion_control import advance, run


class CoMotionTest(unittest.TestCase):
    def test_no_reliable_support_holds_belief(self):
        p = np.array([50., 20.])
        points = np.zeros((4,2))
        estimate, updated = advance(p, points, points+2, np.array([True,True,False,False]))
        self.assertFalse(updated)
        np.testing.assert_array_equal(estimate,p)

    def test_matched_video_needs_the_observed_association(self):
        d = run(4)
        self.assertTrue(d["future_frame_truncation_verified"])
        self.assertTrue(d["matched_post_gap_rgb_verified"])
        m = d["means_px"]
        self.assertLess(m["correct_support"][7], .1)
        self.assertGreater(m["swapped_support"][7],1)
        self.assertGreater(m["screen_hold"][7],1)


if __name__=="__main__":
    unittest.main()
