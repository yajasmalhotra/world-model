import unittest

import numpy as np

from scripts.evaluate_rgb_hidden_forecast import batch_priors, first_returns, prior_at


class RGBForecastTest(unittest.TestCase):
    def test_prior_does_not_use_return_frame(self):
        track=np.zeros((1,13,2))
        track[0,:,0]=np.arange(13)
        visible=np.ones((1,13),bool)
        visible[0,8:10]=False
        p=prior_at(track,visible,0,10)
        self.assertAlmostEqual(p[0,0],7)
        self.assertAlmostEqual(p[1,0],10)
        self.assertLess(p[2,0],10)
        track[:,10:]=999
        visible[:,10:]=False
        np.testing.assert_array_equal(p,prior_at(track,visible,0,10))
        self.assertIsNone(prior_at(track,visible,0,8))

    def test_short_history_is_not_eligible(self):
        track=np.zeros((1,13,2))
        visible=np.ones((1,13),bool)
        visible[0,2]=False
        visible[0,7:9]=False
        self.assertIsNone(prior_at(track,visible,0,9))

    def test_batch_matches_scalar_and_gates_stale_or_fast_motion(self):
        track=np.zeros((2,30,2))
        track[:,:,0]=np.arange(30)*np.array([[1],[8]])
        visible=np.ones((2,30),bool)
        visible[:,8:]=False
        pts=np.array([0,0,1,0])
        ts=np.array([10,27,10,7])
        idx,p=batch_priors(track,visible,pts,ts)
        np.testing.assert_array_equal(idx,[0,1,2])
        for i in idx:
            np.testing.assert_allclose(p[i,:3],prior_at(track,visible,pts[i],ts[i]))
        self.assertGreater(p[0,3,0],p[0,0,0])
        np.testing.assert_array_equal(p[1:,3],p[1:,0])

    def test_exclude_out_of_frame_and_first_query(self):
        v=np.array([1,0,1,1,0,0,1,1],bool)
        good=np.ones(v.shape,bool)
        self.assertEqual(list(first_returns(v,good,3)),[(6,2)])
        good[4]=False
        self.assertEqual(list(first_returns(v,good,3)),[])


if __name__=="__main__":
    unittest.main()
