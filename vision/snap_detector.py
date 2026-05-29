import math


class SnapDetector:
    """
    Detects a finger-snap gesture using MediaPipe raw normalized landmarks.

    Snap = thumb tip (lm 4) and middle finger tip (lm 12) rapidly close
    then separate. Uses normalized landmark coords (0–1 range).

    ── Why the original thresholds were wrong ───────────────────────────
    CLOSE_THRESH=0.04 was too tight: real MediaPipe thumb+middle dist
    during a snap ranges from ~0.02–0.07 depending on hand size and
    camera distance.  0.07 is reliable across users.

    SNAP_MAX_FRAMES=8 was too short: TRACKING_INTERVAL=3 means cached
    landmarks replay 3× per real detection frame, burning the timer 3×
    faster than intended.  20 frames = ~6-7 real detections at 30fps.

    Returns "single", "double", or None from update().
    Completely independent of is_pinching() which uses lm 4 + lm 8.
    """

    SNAP_CLOSE_THRESH  = 0.07   # thumb+middle "touching" (was 0.04 — too tight)
    SNAP_OPEN_THRESH   = 0.13   # thumb+middle "separated"  (was 0.08)
    SNAP_MIN_FRAMES    = 1      # 1 close frame is enough (was 2)
    SNAP_MAX_FRAMES    = 20     # frames to reopen; was 8 — too few with caching
    SNAP_DEBOUNCE_SEC  = 0.35
    DOUBLE_SNAP_WINDOW = 0.80

    _OPEN    = "OPEN"
    _CLOSING = "CLOSING"

    def __init__(self):
        self._fsm_state    = self._OPEN
        self._close_frames = 0
        self._open_timer   = 0
        self._last_snap_t  = 0.0
        self._snap_history = []

    # ------------------------------------------------------------------
    def update(self, hand_landmarks_list, timestamp_sec: float):
        """
        hand_landmarks_list : list of MediaPipe NormalizedLandmarkList objects
        timestamp_sec       : current time (time.time())
        Returns: "single" | "double" | None
        """
        if not hand_landmarks_list:
            self._reset_fsm()
            return None

        # Minimum thumb-tip → middle-tip distance across all hands
        min_dist = float("inf")
        for hand_lm in hand_landmarks_list:
            lms    = hand_lm.landmark
            thumb  = lms[4]
            middle = lms[12]
            d      = math.hypot(thumb.x - middle.x, thumb.y - middle.y)
            if d < min_dist:
                min_dist = d

        snap_confirmed = False

        if self._fsm_state == self._OPEN:
            if min_dist < self.SNAP_CLOSE_THRESH:
                self._fsm_state    = self._CLOSING
                self._close_frames = 1
                self._open_timer   = 0

        elif self._fsm_state == self._CLOSING:
            self._open_timer += 1

            if min_dist < self.SNAP_CLOSE_THRESH:
                self._close_frames += 1

            elif min_dist > self.SNAP_OPEN_THRESH:
                # Hand opened — validate snap
                if (self._close_frames >= self.SNAP_MIN_FRAMES and
                        self._open_timer  <= self.SNAP_MAX_FRAMES):
                    snap_confirmed = True
                self._reset_fsm()

            else:
                # In hysteresis band — keep waiting
                if self._open_timer > self.SNAP_MAX_FRAMES:
                    self._reset_fsm()   # timed out

        if not snap_confirmed:
            return None

        # Debounce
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

    def _reset_fsm(self):
        self._fsm_state    = self._OPEN
        self._close_frames = 0
        self._open_timer   = 0
