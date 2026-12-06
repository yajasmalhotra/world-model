import unittest

import numpy as np

from scripts.evaluate_verified_anchor import choose_placebo, group_id, verified


class TestVerifiedAnchor(unittest.TestCase):
    def test_placebo_matches_counts_by_stratum(self):
        candidates=np.array([1,1,1,1,1,0,1,1],dtype=bool)
        accept=np.array([1,0,0,1,0,0,1,1],dtype=bool)
        groups=np.array([0,0,0,1,1,1,2,2])
        for seed in range(9):
            p=choose_placebo(candidates,accept,groups,np.random.default_rng(seed))
            self.assertFalse(np.any(p&~candidates))
            for group in range(3):
                self.assertEqual(p[groups==group].sum(),accept[groups==group].sum())

    def test_excludes_underlying_scene_even_with_different_recording_suffix(self):
        self.assertEqual(group_id("scene_d78_0318_3rd"),group_id("scene_d78_ego1"))
        self.assertEqual(group_id("ani12_new_f"),group_id("anima12_3rd"))
        self.assertEqual(group_id("egobody_egocentric"),group_id("egobody_3rd"))

    def test_confirms_matching_observation_not_distractor_and_is_prefix_causal(self):
        rng=np.random.default_rng(17)
        patch=rng.integers(30,230,(13,13),dtype=np.uint8)
        frames=np.zeros((4,64,64),dtype=np.uint8)
        xs=(20,22,26,28)
        for i,x in enumerate(xs):
            frames[i,14:27,x-6:x+7]=patch if i<2 else 255-patch
        query=np.array([[0,20,20]],dtype=np.float32)
        direct=np.array([[[x,20] for x in xs]],dtype=np.float32)
        occ=np.zeros((1,4),dtype=bool)
        path,stamps,eligible,accept,_=verified(frames,query,direct,occ)
        np.testing.assert_array_equal(path[0,:,0],[20,22,22,22])
        np.testing.assert_array_equal(stamps[0],[0,1,1,1])
        np.testing.assert_array_equal(eligible[0],[False,True,True,True])
        np.testing.assert_array_equal(accept[0],[False,True,False,False])
        short=verified(frames[:2],query,direct[:,:2],occ[:,:2])
        np.testing.assert_array_equal(path[:,:2],short[0])


if __name__=="__main__":
    unittest.main()
