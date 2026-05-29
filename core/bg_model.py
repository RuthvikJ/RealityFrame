import numpy as np


class BackgroundModel:
    """
    Builds a stable background model from the first CAPTURE_FRAMES frames
    using a per-channel median, then slowly adapts to lighting drift.
    """

    CAPTURE_FRAMES = 30
    ADAPT_RATE     = 0.004   # slow EMA for lighting drift correction

    def __init__(self):
        self._frames: list         = []
        self._model: np.ndarray    = None   # float32 (H, W, 3)
        self.frames_collected: int = 0
        self.ready: bool           = False

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray) -> bool:
        """
        Call every frame unconditionally.
        Returns True once the model is ready.
        """
        if not self.ready:
            self._frames.append(frame.astype(np.float32))
            self.frames_collected = len(self._frames)

            if self.frames_collected >= self.CAPTURE_FRAMES:
                stack        = np.stack(self._frames, axis=0)   # (N, H, W, 3)
                self._model  = np.median(stack, axis=0).astype(np.float32)
                self._frames = []   # free memory
                self.ready   = True
        else:
            # Slow EMA: correct for lamp flicker, sun movement, etc.
            self._model += self.ADAPT_RATE * (frame.astype(np.float32) - self._model)

        return self.ready

    # ------------------------------------------------------------------
    def get(self) -> np.ndarray:
        """Returns the current background model as uint8, or None if not ready."""
        if self._model is None:
            return None
        return np.clip(self._model, 0, 255).astype(np.uint8)

    def is_ready(self) -> bool:
        return self.ready
