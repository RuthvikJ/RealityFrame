import cv2
import numpy as np
from .base_effect import BaseEffect


class SketchEffect(BaseEffect):
    """
    Pencil sketch effect.
    Uses color-dodge blend, kernel scaled to ROI.
    """

    def process(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0:
            return roi

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        inv = 255 - gray

        h = roi.shape[0]
        k = max(21, int(h / 12))
        k = k if k % 2 == 1 else k + 1
        blur = cv2.GaussianBlur(inv, (k, k), 0)

        invblur = 255 - blur
        sketch = cv2.divide(gray, invblur, scale=256.0)

        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
