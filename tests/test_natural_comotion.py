import unittest

import numpy as np

from scripts.evaluate_natural_comotion import cases, source_id, support_shift


class NaturalCoMotionTests(unittest.TestCase):
    def test_scores_no_return_and_rejects_out_of_frame_at_horizon(self):
        vis=np.ones((2,16),dtype=bool)
        vis[:,4:]=False
        valid=np.ones_like(vis)
        valid[1,10:]=False
        self.assertEqual(list(cases(vis,valid,[0,0])),[(0,4,11)])

    def test_camera_motion_removed_from_support_residual(self):
        p=np.array([30.,30.])
        old={j:np.array([35.+j,32.]) for j in range(3)}
        new={j:x+[5.,0.] for j,x in old.items()}
        affine=np.array([[1.,0.,2.],[0.,1.,0.]])
        shift=support_shift(tuple(old),old,new,affine,p)
        np.testing.assert_array_equal(shift,[3.,0.])
        self.assertIsNone(support_shift((0,1),old,new,affine,p))

    def test_group_alternate_camera_names(self):
        self.assertEqual(source_id("dancingroom1_3rd2"),source_id("dancingroom1_1st"))
        self.assertEqual(source_id("seminar_g110_0315_ego1"),source_id("seminar_g110_0315_3rd"))


if __name__=="__main__":
    unittest.main()
