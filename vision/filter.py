from typing import Tuple, Optional

class EMAFilter:
    def __init__(self, alpha: float = 0.4, max_misses: int = 5):
        """
        Exponential Moving Average filter to smooth bounding box coordinates.
        alpha: Smoothing factor (0 < alpha <= 1). Lower = smoother but more lag.
        max_misses: Frames to hold the last valid box before returning None.
        """
        self.alpha = alpha
        self.current_val = None
        self.max_misses = max_misses
        self.missed_frames = 0
        
    def update(self, new_val: Optional[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int, int, int]]:
        """Updates the filter with a new bounding box and returns the smoothed version."""
        if new_val is None:
            self.missed_frames += 1
            if self.missed_frames >= self.max_misses:
                self.current_val = None
                return None
            return self.current_val
            
        self.missed_frames = 0
        
        if self.current_val is None:
            self.current_val = new_val
            return self.current_val
            
        # Apply EMA to all 4 coordinates (x_min, y_min, x_max, y_max)
        smoothed = tuple(
            int(self.alpha * n + (1 - self.alpha) * c)
            for n, c in zip(new_val, self.current_val)
        )
        self.current_val = smoothed
        return self.current_val
