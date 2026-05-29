"""
DisappearEffect — Phase 5
Person segmentation + dissolve into background.

Uses MediaPipe Tasks ImageSegmenter (VIDEO mode, float32 confidence masks).
Segmenter runs every 2nd frame on the ROI crop only for performance.
All compositing is numpy float32 — no cv2.bitwise_and.
"""

import os
import cv2
import numpy as np
import urllib.request

# ---------------------------------------------------------------------------
# MediaPipe Tasks API imports
# ---------------------------------------------------------------------------
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "selfie_multiclass_256x256.tflite")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_multiclass_256x256/float32/latest/"
    "selfie_multiclass_256x256.tflite"
)

# Dissolve state constants
_IDLE        = 0
_DISSOLVING  = 1   # t: 0.0 → 1.0
_INVISIBLE   = 2   # t = 1.0
_REAPPEARING = 3   # t: 1.0 → 0.0

DISSOLVE_FRAMES = 20          # frames to complete full dissolve / reappear
EMA_ALPHA       = 0.78        # temporal smoothing on person mask


def _ease_out_cubic(t: float) -> float:
    """Maps linear progress t∈[0,1] → ease-out-cubic ∈[0,1]."""
    return 1.0 - (1.0 - t) ** 3


class DisappearEffect:
    def __init__(self):
        self._available = False
        self._segmenter = None
        self._prev_mask = None       # float32 (H, W) — EMA smoothed
        self._last_mask = None       # exposed via last_mask property
        self._seg_frame_cnt = 0      # for every-2nd-frame throttle

        # Dissolve state
        self._state = _IDLE
        self._t     = 0.0            # progress 0→1
        self._speed = 1.0 / DISSOLVE_FRAMES

        self._init_segmenter()

    # ------------------------------------------------------------------
    def _init_segmenter(self):
        try:
            if not os.path.exists(MODEL_PATH):
                os.makedirs(MODEL_DIR, exist_ok=True)
                print("[DisappearEffect] Downloading segmentation model (~4 MB)…")
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
                print("[DisappearEffect] Model downloaded.")

            options = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=MODEL_PATH
                ),
                running_mode=mp_vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._segmenter = mp_vision.ImageSegmenter.create_from_options(options)
            self._available = True
            print("[DisappearEffect] Segmenter ready.")
        except Exception as e:
            print(f"[DisappearEffect] Init failed ({e}). Effect disabled.")
            self._available = False

    # ------------------------------------------------------------------
    def _run_segmentation(self, roi_rgb: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """
        Runs segmenter on the ROI (RGB), returns person mask float32 (H,W)∈[0,1].
        Runs every 2nd frame; reuses prev_mask on skipped frames.
        """
        h, w = roi_rgb.shape[:2]
        self._seg_frame_cnt += 1

        if self._seg_frame_cnt % 2 == 0 and self._prev_mask is not None:
            return self._prev_mask  # reuse cached

        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_rgb)
            result   = self._segmenter.segment_for_video(mp_image, timestamp_ms)
            masks    = result.confidence_masks

            if len(masks) == 2:
                # Binary model: index 1 = person
                raw = masks[1].numpy_view().copy()
            else:
                # Multiclass: sum all non-background classes (1..N-1)
                raw = np.zeros((h, w), dtype=np.float32)
                for i in range(1, len(masks)):
                    raw += masks[i].numpy_view()
                raw = np.clip(raw, 0.0, 1.0)

            # Resize to ROI size if segmenter output differs
            if raw.shape != (h, w):
                raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)

        except Exception:
            raw = self._prev_mask if self._prev_mask is not None else np.zeros((h, w), np.float32)

        # EMA temporal smoothing (eliminates flicker)
        if self._prev_mask is not None and self._prev_mask.shape == raw.shape:
            raw = EMA_ALPHA * raw + (1.0 - EMA_ALPHA) * self._prev_mask

        self._prev_mask = raw
        return raw

    # ------------------------------------------------------------------
    def _chromatic_shift(self, roi: np.ndarray, t_progress: float) -> np.ndarray:
        """Chromatic aberration flash on early frames of dissolve (t < 0.25)."""
        if t_progress >= 0.25:
            return roi
        shift = int((0.25 - t_progress) * 14)
        b, g, r = cv2.split(roi)
        r = np.roll(r,  shift, axis=1)
        b = np.roll(b, -shift, axis=1)
        return cv2.merge([b, g, r])

    # ------------------------------------------------------------------
    def process(self, roi: np.ndarray, bg_crop: np.ndarray,
                timestamp_ms: int) -> np.ndarray:
        """
        roi       : current ROI from webcam (BGR uint8)
        bg_crop   : matching crop from BackgroundModel (BGR uint8)
        timestamp_ms: monotonically increasing ms timestamp

        Returns processed ROI (BGR uint8).
        Also updates self._last_mask for CloneEffect to reuse.
        """
        if roi.size == 0:
            return roi

        # Ensure bg_crop matches roi size
        h, w = roi.shape[:2]
        if bg_crop.shape[:2] != (h, w):
            bg_crop = cv2.resize(bg_crop, (w, h))

        # ── Segmentation ────────────────────────────────────────────
        roi_rgb  = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        mask     = self._run_segmentation(roi_rgb, timestamp_ms)
        self._last_mask = mask   # expose for CloneEffect

        if not self._available:
            return roi.copy()

        # ── Dissolve state machine ───────────────────────────────────
        if self._state == _DISSOLVING:
            self._t = min(1.0, self._t + self._speed)
            if self._t >= 1.0:
                self._state = _INVISIBLE

        elif self._state == _REAPPEARING:
            self._t = max(0.0, self._t - self._speed)
            if self._t <= 0.0:
                self._state = _IDLE

        # ── If no dissolve active: just return roi (mask already updated) ──
        if self._state == _IDLE:
            return roi.copy()

        # ── Chromatic aberration on entry / exit ─────────────────────
        display_roi = self._chromatic_shift(roi, self._t)

        # ── Ease-out-cubic dissolve progress ────────────────────────
        ease_alpha = _ease_out_cubic(self._t)   # 0=visible, 1=invisible

        # ── Feathered float compositing ──────────────────────────────
        feathered  = cv2.GaussianBlur(mask, (15, 15), 0)
        f3         = np.stack([feathered] * 3, axis=-1)        # (H,W,3)
        composite  = f3 * ease_alpha                            # dissolve weight

        roi_f = display_roi.astype(np.float32)
        bg_f  = bg_crop.astype(np.float32)

        out = roi_f * (1.0 - composite) + bg_f * composite     # mask=1 → bg
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    def trigger_disappear(self):
        if self._state not in (_DISSOLVING, _INVISIBLE):
            self._state = _DISSOLVING
            self._t     = 0.0

    def trigger_reappear(self):
        if self._state not in (_REAPPEARING, _IDLE):
            self._state = _REAPPEARING
            # If already fully invisible, start from t=1.0
            if self._t < 0.5:
                self._t = 1.0

    # ------------------------------------------------------------------
    @property
    def last_mask(self) -> np.ndarray:
        """Person mask float32 (H,W) — reused by CloneEffect. May be None."""
        return self._last_mask

    @property
    def is_invisible(self) -> bool:
        return self._state == _INVISIBLE

    @property
    def is_animating(self) -> bool:
        return self._state in (_DISSOLVING, _REAPPEARING)

    def close(self):
        if self._segmenter is not None:
            try:
                self._segmenter.close()
            except Exception:
                pass
