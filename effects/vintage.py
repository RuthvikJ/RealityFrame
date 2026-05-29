import cv2
import numpy as np
from .base_effect import BaseEffect


class VintageEffect(BaseEffect):
    def __init__(self):
        super().__init__()
        self.sepia_matrix = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ])

    def process(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0:
            return roi
        return np.clip(cv2.transform(roi, self.sepia_matrix), 0, 255).astype(np.uint8)
