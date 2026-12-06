import io
import pickle
import unittest
import numpy as np
from PIL import Image
from scripts.evaluate_robotap_transfer import ClipUnpickler, re_detection


class TransferTest(unittest.TestCase):
    def test_pickle_streams_multiple_named_clips(self):
        data = {str(i): {"points": np.ones((1,1,2)), "occluded": np.zeros((1,1)),
                         "video": np.full((1,64,64,3), i, dtype=np.uint8)} for i in range(4)}
        observations = []
        result = ClipUnpickler(io.BytesIO(pickle.dumps(data,protocol=4)),
                               lambda name, clip: observations.append((name, int(clip["video"][0,0,0,0])))).load()
        self.assertEqual(observations, [(str(i), i) for i in range(4)])
        self.assertEqual(result, {str(i): {} for i in range(4)})

    def test_framewise_decode_matches_resize_and_can_skip_cached_clip(self):
        frames = np.arange(2*12*13*3, dtype=np.uint8).reshape(2,12,13,3)
        items = {name: {"points": np.zeros((1,2,2)), "occluded": np.zeros((1,2),dtype=bool),
                        "video": frames.copy()} for name in ("cached", "new")}
        observed = {}
        ClipUnpickler(io.BytesIO(pickle.dumps(items,protocol=4)),
                      lambda name, item: observed.update({name:item["video"]}),
                      lambda name: name == "cached").load()
        expected = np.stack([np.asarray(Image.fromarray(f).resize((256,256),Image.Resampling.LANCZOS))
                             for f in frames])
        self.assertEqual(observed["cached"].shape, (0,256,256,3))
        np.testing.assert_array_equal(observed["new"], expected)

    def test_redetection_counts_only_record_gaps_after_query(self):
        visible = np.array([[False, False, True, False, True, False, True, False, False, False, False, True]])
        xy = np.zeros((1, 12, 2))
        ex = {"query_points": np.array([[[2, 0, 0]]]), "target_points": xy[None], "occluded": (~visible)[None]}
        metrics, counts = re_detection(ex, xy, ~visible)
        self.assertEqual(counts, [2, 1, 0, 0, 0])
        self.assertEqual(metrics, [1., 1., None, None, None])
        blind, _ = re_detection(ex, xy, np.ones_like(visible))
        self.assertEqual(blind[:2], [0., 0.])


if __name__ == "__main__":
    unittest.main()
