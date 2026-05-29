import cv2
import numpy as np
from .base_effect import BaseEffect

class GhostEffect(BaseEffect):
    def __init__(self):
        super().__init__()
        # Pre-build the blue tint array once (updated per ROI size on demand)
        self._tint_cache = {}

    def process(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0: return roi

        # Invert grayscale + histogram equalization for X-ray look
        gray     = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)
        equalized = cv2.equalizeHist(inverted)

        # Soft glow overlay
        glow    = cv2.GaussianBlur(equalized, (15, 15), 0)
        blended = cv2.addWeighted(equalized, 0.8, glow, 0.2, 0)

        # Convert to BGR and add slight blue tint
        bgr = cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)

        key = roi.shape[:2]
        if key not in self._tint_cache:
            tint = np.zeros_like(bgr)
            tint[:, :] = [30, 20, 0]   # BGR: slight blue-white tint
            self._tint_cache[key] = tint
        
        return cv2.add(bgr, self._tint_cache[key])
