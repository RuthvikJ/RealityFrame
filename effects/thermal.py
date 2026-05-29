import cv2
import numpy as np
from .base_effect import BaseEffect

class ThermalEffect(BaseEffect):
    def process(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0: return roi
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Bilateral filter before colormap: prevents pixelated blobs,
        # gives smooth heat-zone transitions like a real IR camera
        smooth = cv2.bilateralFilter(gray, 9, 75, 75)
        return cv2.applyColorMap(smooth, cv2.COLORMAP_JET)
