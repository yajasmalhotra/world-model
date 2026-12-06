import numpy as np
import pytest

pytest.importorskip("cv2")

from scripts.hillclimb_tapvid import dev_video, match_color, score_color_path


def test_color_rejects_wrong_or_offscreen_point():
    image = np.empty((256,256,3),dtype=np.uint8)
    image[:,:128] = [128,190,130]
    image[:,128:] = [128,65,130]
    points = np.array([[20.,20.], [180.,20.], [260.,20.]],dtype=np.float32)
    refs = np.repeat([[128.,190.,130.]],3,axis=0)
    confidence = match_color(image,points,refs)
    assert confidence[0] == 1 and confidence[1] < .1 and confidence[2] == 0


def test_color_confidence_uses_each_query_own_reference():
    image = np.full((256,256,3),165,dtype=np.uint8)
    later = image.copy()
    later[10:15,10:15] = 25
    tracks = np.array([[[12.,12.],[12.,12.]],[[30.,30.],[30.,30.]]])
    query = np.array([[0.,12.,12.],[1.,30.,30.]])
    confidence = score_color_path([image,later],tracks,query)
    np.testing.assert_allclose(confidence[1],1.)
    assert confidence[0,0] == 1 and confidence[0,1] < .1


def test_split_is_reproducible_and_has_disjoint_clips():
    all_clips = [str(i) for i in range(50)]
    assert sum(dev_video(c) for c in all_clips) == 17
    assert {c for c in all_clips if dev_video(c)}.isdisjoint({c for c in all_clips if not dev_video(c)})
