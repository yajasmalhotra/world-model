import unittest

import numpy as np

from scripts.point_appearance_bank import AppearanceBank


class TestAppearanceBank(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(932)
        self.frame=rng.integers(0,256,(128,128),dtype=np.uint8)
        self.patch=self.frame[58:71,58:71].copy()
        self.point=np.array([[64,64]])
        self.indices=np.array([0])
        self.empty=np.array([],dtype=int)

    def test_gated_write_requires_streak_and_freezes_during_loss(self):
        bank=AppearanceBank(1,gated=True)
        bank.initialize(0,self.patch)
        bank.observe(0,self.frame,self.indices,self.point,self.empty)
        self.assertEqual(bank.writes,0)
        for t in range(1,7):
            bank.observe(t,self.frame,self.indices,self.point,self.empty)
        self.assertEqual(bank.writes,1)
        original=bank.original[0].copy()
        for t in range(7,21):
            bank.observe(t,255-self.frame,self.empty,self.point,self.indices)
        self.assertEqual(bank.writes,1)
        self.assertEqual(bank.streak[0],0)
        np.testing.assert_array_equal(bank.original[0],original)

    def test_gate_rejects_drift_that_ungated_bank_stores(self):
        gated=AppearanceBank(1,gated=True)
        ungated=AppearanceBank(1,gated=False)
        for bank in (gated,ungated):
            bank.initialize(0,255-self.patch)
            for t in range(1,7):
                bank.observe(t,self.frame,self.indices,self.point,self.empty)
        self.assertEqual(gated.writes,0)
        self.assertEqual(ungated.writes,1)

    def test_local_recovery_and_no_radius_expansion(self):
        bank=AppearanceBank(1,gated=False)
        bank.initialize(0,self.patch)
        bank.observe(6,self.frame,self.indices,self.point,self.empty)
        np.testing.assert_array_equal(bank.recover(0,self.frame,[70,64],1),[64,64])
        self.assertIsNone(bank.recover(0,self.frame,[17,17],1))


if __name__=="__main__":
    unittest.main()
