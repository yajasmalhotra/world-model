from collections import deque

import cv2
import numpy as np

from scripts.evaluate_tapvid_memory import patch_at


def similarity(a, b):
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


class AppearanceBank:
    def __init__(self, points, *, gated):
        self.gated = gated
        self.original = [None] * points
        self.bank = [deque(maxlen=3) for _ in range(points)]
        self.streak = np.zeros(points, dtype=np.int32)
        self.writes = 0
        self.recoveries = 0

    def initialize(self, idx, patch):
        self.original[idx] = patch.copy()

    def observe(self, t, frame, accepted, positions, lost):
        self.streak[lost] = 0
        self.streak[accepted] += 1
        if t % 6:
            return
        for idx in accepted:
            if self.gated and self.streak[idx] < 6:
                continue
            x, y = positions[idx]
            if not (6 <= x < frame.shape[1] - 6 and 6 <= y < frame.shape[0] - 6):
                continue
            patch = patch_at(frame, positions[idx])
            if patch.std() < 6:
                continue
            if self.gated:
                original = self.original[idx]
                if original.std() < 6 or similarity(patch, original) < .65:
                    continue
            if self.bank[idx] and similarity(patch, self.bank[idx][-1]) >= .98:
                continue
            self.bank[idx].append(patch)
            self.writes += 1

    def recover(self, idx, frame, predicted, age):
        if not self.bank[idx]:
            return None
        radius = min(61, 17 + 3 * age)
        x, y = np.rint(predicted).astype(int)
        x0, y0 = max(0, x-radius-6), max(0, y-radius-6)
        x1, y1 = min(frame.shape[1], x+radius+7), min(frame.shape[0], y+radius+7)
        if x1-x0 < 13 or y1-y0 < 13:
            return None
        maps = [cv2.matchTemplate(frame[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
                for patch in self.bank[idx]]
        scores = np.maximum.reduce(maps)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        if best < .86:
            return None
        scores[max(0,v-4):v+5,max(0,u-4):u+5] = -1
        if best - scores.max() < .07:
            return None
        self.recoveries += 1
        return np.array([x0+u+6, y0+v+6], dtype=np.float32)
