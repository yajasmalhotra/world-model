from io import BytesIO

import numpy as np
import pytest

from scripts.evaluate_persistbench_motion import load_dict
from src.models.camera_motion_memory import extrapolate, lift, project, tangent_velocity, triangulated_hold, unit


def test_rotation_roundtrip():
    rotations = np.array([[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]])
    intrinsic = np.array([[600., 0., 512.], [0., 600., 384.], [0., 0., 1.]])
    pixels = np.array([[555., 320.]])
    rays = lift(pixels, intrinsic, rotations)
    projected, front = project(rays, intrinsic, rotations)
    np.testing.assert_allclose(projected, pixels)
    assert front.all()


def test_damped_motion_preserves_direction_and_limits_travel():
    t = np.arange(7) * .05
    rays = np.c_[np.cos(t), np.sin(t), np.zeros(len(t))]
    vel = tangent_velocity(rays, np.arange(len(t)))
    np.testing.assert_allclose(np.linalg.norm(vel), .05, atol=1e-10)
    world_cv = extrapolate(rays[-1], vel, np.array([12]), np.inf)[0]
    damping = extrapolate(rays[-1], vel, np.array([12]), 4)[0]
    assert rays[-1] @ world_cv < rays[-1] @ damping < 1


def test_restricted_numpy_fixture():
    data = BytesIO()
    np.save(data, {"view_0_visibility": np.array([1., 0.])})
    np.testing.assert_array_equal(load_dict(data.getvalue())["view_0_visibility"], [1., 0.])
    data = BytesIO()
    np.save(data, {"class": PathLikeNotInNumpy})
    with pytest.raises(Exception, match="Unexpected NumPy"):
        load_dict(data.getvalue())


class PathLikeNotInNumpy:
    pass


def test_triangulation_follows_camera_translation():
    cameras = np.array([[0., 0, 0], [.5, 0, 0], [1., 0, 0]])
    target = np.array([.25, 1., 4.])
    future_cameras = np.array([[1.5, 0, 0], [2., 0, 0]])
    rays = unit(target - cameras)
    np.testing.assert_allclose(triangulated_hold(rays, cameras, future_cameras), unit(target - future_cameras))
    np.testing.assert_allclose(triangulated_hold(np.repeat(rays[0:1], 3, axis=0), cameras, future_cameras),
                               np.broadcast_to(rays[0], (2, 3)))
