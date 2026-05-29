"""
CloneEffect — Phase 6 (Time Fracture)
Maintains a rolling buffer of past ROI frames and composites ghostly
temporal echoes with a blue-cyan age tint.

Reuses person mask from DisappearEffect.last_mask — no second segmenter.
Buffer stored as uint8 (4× less memory than float32).
Float32 conversion only during the blend step.
"""

import cv2
import numpy as np
from collections import deque

BUFFER_SIZE   = 45   # 1.5 s at 30 fps
CLONE_SPACING = 15   # sample every 15th frame → 3 echoes
EXIT_FRAMES   = 15   # frames to fade echoes out on trigger_exit()


class CloneEffect:
    def __init__(self):
        # Each entry: (roi_uint8, person_mask_float32)
        self._buffer = deque(maxlen=BUFFER_SIZE)
        self._active   = False
        self._exiting  = False
        self._exit_t   = 0.0           # 1.0 → 0.0 over EXIT_FRAMES
        self._exit_spd = 1.0 / EXIT_FRAMES

    # ------------------------------------------------------------------
    def process(self, current_roi: np.ndarray, bg_crop: np.ndarray,
                person_mask_smooth: np.ndarray) -> np.ndarray:
        """
        current_roi       : live webcam ROI (BGR uint8)
        bg_crop           : background model crop (BGR uint8)
        person_mask_smooth: float32 (H,W) from DisappearEffect.last_mask

        Returns composited frame with temporal echoes (BGR uint8).
        """
        h, w = current_roi.shape[:2]

        # Ensure bg_crop matches
        if bg_crop.shape[:2] != (h, w):
            bg_crop = cv2.resize(bg_crop, (w, h))

        # Push current frame into buffer (always, even while exiting)
        if person_mask_smooth is not None:
            self._buffer.append(
                (current_roi.copy(), person_mask_smooth.copy())
            )

        # Exit fade
        if self._exiting:
            self._exit_t = max(0.0, self._exit_t - self._exit_spd)
            if self._exit_t <= 0.0:
                self._exiting = False
                self._active  = False
                return current_roi.copy()
        else:
            self._exit_t = 1.0

        # Sample echoes evenly from buffer
        buf_list = list(self._buffer)
        sampled  = buf_list[::CLONE_SPACING]   # oldest→newest
        n        = len(sampled)
        if n == 0:
            return current_roi.copy()

        # Start from background, layer echoes oldest→newest
        result = bg_crop.astype(np.float32)

        for i, (past_roi, past_mask) in enumerate(sampled):
            # age_ratio: 0 = oldest echo, 1 = newest echo
            age_ratio = i / max(n - 1, 1)
            opacity   = (age_ratio + 0.1) * 0.55 * self._exit_t

            # Past ROI may differ in size if portal resized
            if past_roi.shape[:2] != (h, w):
                past_roi  = cv2.resize(past_roi,  (w, h))
                past_mask = cv2.resize(past_mask, (w, h))

            tinted    = self._tint_clone(past_roi, 1.0 - age_ratio)
            feathered = cv2.GaussianBlur(past_mask, (11, 11), 0)
            f3        = np.stack([feathered * opacity] * 3, axis=-1)
            result    = result * (1.0 - f3) + tinted.astype(np.float32) * f3

        return np.clip(result, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    @staticmethod
    def _tint_clone(roi: np.ndarray, age_ratio: float) -> np.ndarray:
        """Older echoes get a blue-cyan tint to distinguish from current self."""
        tint = np.zeros(roi.shape, dtype=np.float32)
        tint[:, :, 0] =  age_ratio * 35   # boost Blue channel
        tint[:, :, 2] = -age_ratio * 20   # reduce Red channel
        return np.clip(roi.astype(np.float32) + tint, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    def trigger_exit(self):
        """Begin fading out echoes over EXIT_FRAMES frames."""
        if self._active:
            self._exiting = True
            self._exit_t  = 1.0

    def clear(self):
        """Reset buffer and enter active state."""
        self._buffer.clear()
        self._active  = True
        self._exiting = False
        self._exit_t  = 1.0

    # ------------------------------------------------------------------
    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_exiting(self) -> bool:
        return self._exiting
