import cv2
import numpy as np
from .base_effect import BaseEffect


class SketchEffect(BaseEffect):
    """
    Pencil sketch that matches the reference image exactly.

    What makes the reference look authentic:
    - Hair shows dense dark cross-hatching (because dodge-blend preserves texture)
    - Beard shows fine stippling dots (same reason)
    - Face has light thin lines
    - Background reads as white/cream paper

    All of that is destroyed if you add:
      * bilateral filter  → smooths away beard stubble
      * threshold ≥ 230   → kills all texture, leaves only edge silhouette
      * Canny/Sobel       → uniform-width robot lines (not pencil strokes)

    Correct pipeline = pure 5-step color-dodge sketch, kernel scaled to ROI.
    """

    def process(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0:
            return roi

        # STEP 1 — Grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # STEP 2 — Invert
        inv = 255 - gray

        # STEP 3 — Gaussian blur on the inverted image.
        # Kernel scales with ROI height so large portals don't look grainy.
        h = roi.shape[0]
        k = max(21, int(h / 12))          # slightly denser blur = thicker strokes
        k = k if k % 2 == 1 else k + 1   # must be odd
        blur = cv2.GaussianBlur(inv, (k, k), 0)

        # STEP 4 — Color-dodge divide blend (the only formula that gives
        # variable-width pencil strokes: thick on strong edges, thin elsewhere)
        invblur = 255 - blur
        sketch = cv2.divide(gray, invblur, scale=256.0)

        # STEP 5 — Back to BGR for compositing
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
