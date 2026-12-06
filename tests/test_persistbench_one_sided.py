import unittest

import cv2
import numpy as np

from scripts.persistbench_one_sided import extrapolate_supported


class OneSideTest(unittest.TestCase):
    def test_short_translation_forecast(self):
        rng=np.random.default_rng(41)
        old=cv2.GaussianBlur(rng.integers(0,256,(96,128,3),dtype=np.uint8),(5,5),0)
        shift=lambda n: cv2.warpAffine(old,np.float32([[1,0,n],[0,1,0]]),(128,96))
        last, correct=shift(12),shift(24)
        valid=np.ones(old.shape[:2],bool)
        flows=tuple(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for _ in range(2))
        out,use=extrapolate_supported(old,last,valid,valid,1,1,flows)
        use[:15]=False;use[-15:]=False;use[:,:35]=False;use[:,-35:]=False
        self.assertGreater(use.sum(),1000)
        mae=lambda x: np.abs(x.astype(float)-correct)[use].mean()
        self.assertLess(mae(out),.65*mae(last))


if __name__=="__main__":
    unittest.main()
