import unittest

import cv2
import numpy as np

from scripts.persistbench_flow_bridge import flow_bridge_ray_memory, interpolate_supported


class FlowBridgeTest(unittest.TestCase):
    def test_no_motion_and_unsupported_area_are_not_edited(self):
        rng = np.random.default_rng(42)
        frame = rng.integers(0,256,(48, 64, 3),dtype=np.uint8)
        age = np.full(frame.shape[:2],5,np.int32)
        flow = tuple(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for _ in range(2))
        _, mask = interpolate_supported(frame,frame,age,age,np.ones(age.shape,bool),flow)
        self.assertFalse(mask.any())

    def test_translation_moves_texture_towards_midpoint(self):
        rng = np.random.default_rng(41)
        past = rng.integers(0,256,(96, 128, 3),dtype=np.uint8)
        past = cv2.GaussianBlur(past,(5,5),0)
        shift = lambda n: cv2.warpAffine(past,np.float32([[1,0,n],[0,1,0]]),(128,96))
        future, midpoint = shift(12), shift(6)
        age = np.full(past.shape[:2],5,np.int32)
        use = np.zeros(age.shape,dtype=bool)
        use[16:-16,24:-24]=True
        flow = tuple(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for _ in range(2))
        pred, corrected = interpolate_supported(past,future,age,age,use,flow)
        self.assertGreater(corrected.sum(),1000)
        residual = lambda x: np.abs(x.astype(float)-midpoint)[corrected].mean()
        self.assertLess(residual(pred),.65*residual(past))
        self.assertFalse((corrected & ~use).any())

    def test_current_observations_are_untouched(self):
        data=np.full((2,32,32,3),77,np.uint8)
        cams={"cam_intrinsic":np.array([[25.,0.,16.],[0.,25.,16.],[0.,0.,1.]]),
              "cam_poses":np.repeat(np.eye(4)[None],2,axis=0)}
        out, seen, changed=flow_bridge_ray_memory(data,cams,cams)
        self.assertTrue(seen.all())
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(data,out)


if __name__ == "__main__":
    unittest.main()
