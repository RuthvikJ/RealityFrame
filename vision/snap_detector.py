import math


class SnapDetector:
    """
    Detects a snap gesture using thumb tip (4) and index tip (8).
    Relies on distance, velocity change, and cooldown logic.
    """
    SNAP_DEBOUNCE_SEC  = 0.35
    DOUBLE_SNAP_WINDOW = 0.80
    SNAP_DIST_THRESH   = 0.06     # How close they must be before the snap
    SNAP_VELOCITY_THRESH = 0.05   # How rapidly they must separate

    def __init__(self):
        self._last_dist    = None
        self._last_snap_t  = 0.0
        self._snap_history = []

    def update(self, hand_landmarks_list, timestamp_sec: float):
        """
        hand_landmarks_list : list of MediaPipe NormalizedLandmarkList objects
        timestamp_sec       : current time (time.time())
        Returns: "single" | "double" | None
        """
        if not hand_landmarks_list:
            self._last_dist = None
            return None

        # Minimum thumb-tip (4) → index-tip (8) distance across all hands
        min_dist = float("inf")
        for hand_lm in hand_landmarks_list:
            lms    = hand_lm.landmark
            thumb  = lms[4]
            index  = lms[8]
            d      = math.hypot(thumb.x - index.x, thumb.y - index.y)
            if d < min_dist:
                min_dist = d

        snap_confirmed = False

        if self._last_dist is not None:
            # Velocity = change in distance
            velocity = min_dist - self._last_dist
            
            # Snap triggers if they separate rapidly from a pinched state
            if velocity > self.SNAP_VELOCITY_THRESH and self._last_dist < self.SNAP_DIST_THRESH:
                snap_confirmed = True

        self._last_dist = min_dist

        if not snap_confirmed:
            return None

        # Cooldown logic (debounce)
        if timestamp_sec - self._last_snap_t < self.SNAP_DEBOUNCE_SEC:
            return None

        # Record and check for double snap
        self._last_snap_t = timestamp_sec
        self._snap_history.append(timestamp_sec)
        self._snap_history = [
            t for t in self._snap_history
            if timestamp_sec - t <= self.DOUBLE_SNAP_WINDOW
        ]

        if len(self._snap_history) >= 2:
            self._snap_history.clear()
            return "double"

        return "single"

