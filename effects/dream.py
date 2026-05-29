import cv2
import numpy as np
from .base_effect import BaseEffect

class DreamEffect(BaseEffect):
    def process(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0: return roi
        
        # 1. Soft focus (Slight Gaussian blur)
        soft = cv2.GaussianBlur(roi, (7, 7), 0)
        
        # 2. Intense Bloom (Halation)
        # Extract bright areas
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        mask = cv2.merge([mask, mask, mask])
        
        # Massive blur on bright areas
        bloom = cv2.bitwise_and(roi, mask)
        bloom = cv2.GaussianBlur(bloom, (31, 31), 0)
        
        # 3. Additive blending for a stunning glowing dream look
        dream = cv2.addWeighted(soft, 0.8, bloom, 1.2, 0)
        return np.clip(dream, 0, 255).astype(np.uint8)
