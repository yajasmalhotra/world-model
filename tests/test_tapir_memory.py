import numpy as np
import pytest

pytest.importorskip("cv2")

from scripts.evaluate_tapir_memory import adaptive_color


def test_appearance_memory_is_causal_and_ignores_untrusted_updates():
    neutral = np.full((256,256,3),128,dtype=np.uint8)
    shifted = np.full_like(neutral,121)
    future = np.full_like(neutral,20)
    xy = np.repeat(np.array([[[50.,50.]]]),3,axis=1)
    query = np.array([[0.,50.,50.]])
    confident = np.array([[1.,.95,.95]])
    first = adaptive_color([neutral,shifted,shifted],xy,query,confident)
    changed_future = adaptive_color([neutral,shifted,future],xy,query,confident)
    np.testing.assert_allclose(first[:,:2],changed_future[:,:2])
    untrusted = adaptive_color([neutral,shifted,shifted],xy,query,np.array([[1.,.2,.95]]))
    assert first[0,2] > untrusted[0,2]
    assert untrusted[0,2] == pytest.approx(untrusted[0,1])


def test_calibration_features_are_causal():
    pytest.importorskip("sklearn")
    from scripts.calibrate_tapir_visibility import causal_features
    xy = np.array([[[10.,10.],[12.,10.],[13.,11.],[40.,45.]]])
    probs = np.array([[.9,.7,.5,.3]])
    q = np.array([[0.,10.,10.]])
    before = causal_features(probs,xy,q)
    probs[0,3] = .99
    xy[0,3] = [240,220]
    after = causal_features(probs,xy,q)
    np.testing.assert_array_equal(before[:,:3],after[:,:3])
    assert np.any(before[:,3] != after[:,3])
