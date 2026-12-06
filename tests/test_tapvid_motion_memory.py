import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np

from scripts.evaluate_tapvid_memory import camera_transform, predict_all, transform


def test_transform_moves_a_fixed_screen_point():
    matrix = np.array([[1., 0., 10.], [0., 1., -4.]])
    np.testing.assert_allclose(transform(np.array([[40., 40.]]), matrix), [[50., 36.]])


def test_tracker_output_does_not_depend_on_other_queries():
    cv2.setNumThreads(1)
    f = np.random.default_rng(3).integers(0, 256, (63, 63), dtype=np.uint8)
    g = np.roll(f, 2, axis=1)
    frames = [f, g, np.roll(g, 2, axis=1)]
    matrices = [camera_transform(a, b, 0) for a, b in zip(frames, frames[1:])]
    q = np.array([[0., 26., 28.], [1., 30., 35.]])
    all_points, all_hidden = predict_all(frames, q, matrices, "camera_damped")
    one_point, one_hidden = predict_all(frames, q[:1], matrices, "camera_damped")
    np.testing.assert_allclose(one_point, all_points[:1], atol=1.e-4)
    np.testing.assert_array_equal(one_hidden, all_hidden[:1])
    assert not all_hidden[0, 0] and all_hidden[1, 0]
    np.testing.assert_allclose(one_point[0, -1], [32., 26.], atol=.7)
