import unittest

import cv2
import numpy as np

from scripts.persistbench_patch_cache import patch_cache, patch_pixels, rasterize, triangulate_pixels
from scripts.persistbench_ray_memory import ray_memory


class PatchCacheTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[90., 0., 96.], [0., 90., 80.], [0., 0., 1.]])
        self.identity = np.eye(4)
        self.shift = self.identity.copy()
        self.shift[0, 3] = 0.3

    def test_triangulation_recovers_depth_and_rejects_no_parallax(self):
        old = np.array([[48., 80.], [96., 80.]])
        new = old - [9., 0.]
        np.testing.assert_allclose(triangulate_pixels(old, new, self.identity, self.shift, self.k), 3)
        self.assertTrue(np.isnan(triangulate_pixels(old, old, self.identity, self.identity, self.k)).all())

    def test_depth_splat_respects_current_evidence(self):
        frame = np.zeros((160, 192, 3), np.uint8)
        frame[80, 96] = [20, 50, 80]
        patch = patch_pixels(frame, np.array([[96., 80.]]), np.array([3.]), np.linalg.inv(self.k), radius=0)
        out, age = np.zeros_like(frame), np.full(frame.shape[:2], 5)
        rasterize(out, age, patch, self.identity, self.shift, self.k, 2)
        np.testing.assert_array_equal(out[80, 87], [20, 50, 80])
        self.assertEqual(age[80, 87], 2)
        self.assertFalse(out[80, 96].any())
        out[80, 87], age[80, 87] = 1, 0
        rasterize(out, age, patch, self.identity, self.shift, self.k, 1)
        np.testing.assert_array_equal(out[80, 87], 1)
        rasterize(out, age, patch, self.identity, self.shift, self.k, 1, False)
        np.testing.assert_array_equal(out[80, 96], [20, 50, 80])

    def test_translated_scene_and_causal_prefix(self):
        img = np.random.default_rng(12).integers(0, 256, (160, 192, 3), np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        frames = np.stack([img, np.roll(img, -9, axis=1), np.zeros_like(img)])
        away = self.shift.copy()
        away[0, 3] = 0.6
        away[:3, :3] = np.diag([-1., 1., -1.])
        fixed = away.copy()
        fixed[:3, :3] = np.eye(3)
        camera = lambda poses: dict(cam_poses=np.stack(poses), cam_intrinsic=self.k)
        source, target = camera([self.identity, self.shift, away]), camera([self.identity, self.shift, fixed])
        old, _ = ray_memory(frames, source, target)
        new, _ = patch_cache(frames, source, target, stride=1)
        truth = np.roll(img, -18, axis=1).astype(float)
        self.assertLess(np.abs(new[2].astype(float) - truth).mean(),
                        np.abs(old[2].astype(float) - truth).mean() * 0.97)
        frames[2] = 177
        other, _ = patch_cache(frames, source, target, stride=1)
        np.testing.assert_array_equal(new[:2], other[:2])

    def test_no_translation_falls_back_exactly(self):
        poses = np.stack([self.identity, self.identity])
        poses[1, :3, :3] = np.diag([-1., 1., -1.])
        source = dict(cam_poses=poses, cam_intrinsic=self.k)
        target = dict(cam_poses=np.stack([self.identity] * 2), cam_intrinsic=self.k)
        frames = np.random.default_rng(20).integers(0, 256, (2, 160, 192, 3), np.uint8)
        for actual, expected in zip(patch_cache(frames, source, target, stride=1), ray_memory(frames, source, target)):
            np.testing.assert_array_equal(actual, expected)

    def test_diagnostic_selection_excludes_and_groups_source_videos(self):
        from scripts.evaluate_persistbench_patch_cache import select_cases, source_id

        names = [
            "static/People_Blogs_AAAAAAAAAAA_0001/obj_0001",
            "static/People_Blogs_AAAAAAAAAAA_0002/obj_0002",
            "static/People_Blogs_BBBBBBBBBBB_0001/obj_0001",
            "static/People_Blogs_CCCCCCCCCCC_0001/obj_0001",
        ]
        files = [f"{name}/view_0/video.mp4" for name in names]
        chosen = select_cases(files, {"BBBBBBBBBBB"}, 2, ["static"])
        self.assertEqual({source_id(name) for name in chosen}, {"AAAAAAAAAAA", "CCCCCCCCCCC"})
        self.assertEqual(chosen, select_cases(reversed(files), {"BBBBBBBBBBB"}, 2, ["static"]))
