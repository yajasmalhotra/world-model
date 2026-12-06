import unittest

import numpy as np

from scripts.persistbench_ray_memory import bidirectional_ray_memory, ray_memory, rotation_warp


def yaw(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def camera(angles, k):
    poses = np.repeat(np.eye(4)[None], len(angles), axis=0)
    poses[:, :3, :3] = [yaw(a) for a in angles]
    return {"cam_poses": poses, "cam_intrinsic": k}


class RayMemoryTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[24.,0,16.], [0,24.,16.], [0,0,1.]])

    def test_identity_warp(self):
        frame = np.arange(3072, dtype=np.uint8).reshape(32,32,3)
        out, valid = rotation_warp(frame, yaw(0), yaw(0), self.k, self.k)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(out, frame)

    def test_behind_camera_is_unobserved_and_memory_restores(self):
        frames = np.stack([np.full((32,32,3), 155, np.uint8), np.full((32,32,3), 71, np.uint8)])
        source, target = camera([0,180], self.k), camera([0,0], self.k)
        out, mask = ray_memory(frames, source, target, memory_size=0)
        self.assertFalse(mask[1].any())
        self.assertFalse(out[1].any())
        out, mask = ray_memory(frames, source, target, memory_size=1)
        self.assertTrue(mask[1].all())
        np.testing.assert_array_equal(out[1], frames[0])

    def test_offline_uses_later_allowed_observation(self):
        frames = np.stack([np.full((32,32,3), 10, np.uint8), np.full((32,32,3), 77, np.uint8)])
        source, target = camera([180,0], self.k), camera([0,0], self.k)
        causal, c_mask = ray_memory(frames, source, target)
        offline, o_mask = bidirectional_ray_memory(frames, source, target)
        self.assertFalse(c_mask[0].any())
        self.assertTrue(o_mask[0].all())
        np.testing.assert_array_equal(offline[0], frames[1])
        np.testing.assert_array_equal(offline[1], frames[1])

    def test_causal_and_current_frame_takes_precedence(self):
        frames = np.stack([np.full((32,32,3), x, np.uint8) for x in [10,20,30]])
        source, target = camera([0,180,0], self.k), camera([0,0,0], self.k)
        out, _ = ray_memory(frames, source, target)
        changed = frames.copy()
        changed[2] = 99
        repeat, _ = ray_memory(changed, source, target)
        np.testing.assert_array_equal(out[:2], repeat[:2])
        np.testing.assert_array_equal(out[2], frames[2])


if __name__ == "__main__":
    unittest.main()
