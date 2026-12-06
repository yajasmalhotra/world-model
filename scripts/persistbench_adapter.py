from pathlib import Path
import sys

from persistbench import BaseModel, ModelOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.persistbench_ray_memory import bidirectional_ray_memory, ray_memory


class CausalRayMemory(BaseModel):
    resolution = (288, 384)

    def __init__(self, device="cpu", memory_size=12, keyframe_angle_deg=8.0):
        super().__init__(device)
        self.memory_size = memory_size
        self.keyframe_angle_deg = keyframe_angle_deg

    def predict(self, sample):
        frames, _ = ray_memory(sample.input_frames, sample.input_cameras, sample.target_cameras,
                               self.memory_size, self.keyframe_angle_deg)
        return ModelOutput(frames=frames)


class BidirectionalRayMemory(CausalRayMemory):
    def predict(self, sample):
        frames, _ = bidirectional_ray_memory(sample.input_frames, sample.input_cameras, sample.target_cameras,
                                             self.memory_size, self.keyframe_angle_deg)
        return ModelOutput(frames=frames)


class DepthPatchCache(BaseModel):
    resolution = (288, 384)

    def __init__(self, device="cpu", stride=8, slots=4, bidirectional=False):
        super().__init__(device)
        self.stride = stride
        self.slots = slots
        self.bidirectional = bidirectional

    def predict(self, sample):
        from scripts.persistbench_patch_cache import patch_cache

        frames, _ = patch_cache(sample.input_frames, sample.input_cameras, sample.target_cameras,
                                stride=self.stride, slots=self.slots, bidirectional=self.bidirectional)
        return ModelOutput(frames=frames)


class BidirectionalDepthPatchCache(DepthPatchCache):
    def __init__(self, device="cpu", stride=8, slots=4):
        super().__init__(device, stride, slots, bidirectional=True)
