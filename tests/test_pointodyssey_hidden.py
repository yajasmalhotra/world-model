import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.evaluate_pointodyssey_hidden import evaluate_scene, forecast, hidden_gaps, PAST


class HiddenForecastTest(unittest.TestCase):
    def test_constant_velocity_and_damping(self):
        past=np.column_stack([np.arange(PAST),np.zeros(PAST),np.zeros(PAST)])
        pred,speed=forecast(past,[1,4,16])
        np.testing.assert_allclose(pred[1,:,0],[8,11,23])
        np.testing.assert_allclose(pred[0,:,0],[7,7,7])
        self.assertTrue(np.all(pred[2,:,0]<pred[1,:,0]))
        self.assertAlmostEqual(speed,1.)

    def test_annotation_projection_and_in_frame_filter(self):
        xyz=np.zeros((14,2,3),dtype=np.float32)
        xyz[:,:,0]=np.arange(14)[:,None]*.02
        xyz[:,:,2]=1
        xyz[8:12,1,0]=10
        intrinsic=np.array([[75.,0,50.],[0,75.,50.],[0,0,1.]])
        uv=75*xyz[:,:,:2]+50
        vis=np.ones((14,2),dtype=np.uint8)
        vis[8:12]=0
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"anno.npz"
            np.savez(path,trajs_3d=xyz,trajs_2d=uv,visibs=vis,valids=np.ones_like(vis),
                     intrinsics=intrinsic,extrinsics=np.eye(4))
            r=evaluate_scene(path,"smoke",[100,100])
        self.assertEqual(r["groups"]["all"]["1"]["events"],1)
        self.assertEqual(r["groups"]["moving_prefix"]["4"]["tracks"],1)
        self.assertLess(r["groups"]["all"]["4"]["mean"]["constant_velocity"],1e-7)
        self.assertEqual(r["groups"]["all"]["8"]["events"],0)

    def test_gap_requires_long_visible_prefix_and_reappearance(self):
        visible=np.r_[[True]*8,[False]*4,[True]*2,[False]*5]
        in_frame=np.ones(visible.shape,bool)
        self.assertEqual(list(hidden_gaps(visible,in_frame)),[(8,12)])
        in_frame[10]=False
        self.assertEqual(list(hidden_gaps(visible,in_frame)),[])


if __name__=="__main__":
    unittest.main()
