import cv2
import time
import numpy as np
import logging
from core.config        import config
from core.state         import StateManager, AppState
from core.camera        import CameraManager
from core.bg_model      import BackgroundModel
from vision.tracker     import HandTracker
from vision.gesture     import GestureRecognizer
from vision.filter      import EMAFilter
from vision.snap_detector import SnapDetector
from graphics.renderer  import Renderer
from effects.effect_manager import EffectManager
from effects.disappear  import DisappearEffect
from effects.clone      import CloneEffect

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

TRACKING_INTERVAL = 2   # MediaPipe every 2nd frame (was 3 — too slow for phase gestures)


# ---------------------------------------------------------------------------
# Helper: background capture overlay
# ---------------------------------------------------------------------------
def _draw_bg_capture_overlay(frame: np.ndarray, collected: int, total: int):
    """Draws an instruction overlay while the background model is collecting."""
    h, w = frame.shape[:2]
    # Semi-transparent dark bar at the top
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 70), (20, 20, 20), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)

    msg = f"Step OUT of frame — building background model  [{collected} / {total}]"
    cv2.putText(frame, msg, (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Helper: phase HUD overlays
# ---------------------------------------------------------------------------
def _draw_phase_hud(frame: np.ndarray, clone_mode: bool, is_invisible: bool,
                    bbox):
    """Draws mode label inside/near the portal box + gesture hint at bottom."""
    h, w = frame.shape[:2]

    # Bottom-left gesture hint (reflects actual gesture system)
    hint = "PEACE=vanish   FIST=clone   OPEN PALM=reappear   PINCH=cycle fx"
    cv2.putText(frame, hint, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

    if bbox is None:
        return
    x_min, y_min, x_max, y_max = bbox

    if clone_mode:
        label = "\u25c8 TIME FRACTURE"
        color = (255, 220, 0)   # cyan
    elif is_invisible:
        label = "\u25c8 VANISHED"
        color = (255, 255, 255)
    else:
        return

    # Top-right of ROI
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    tx = max(x_min, x_max - tw - 8)
    ty = max(y_min + 20, y_min)
    cv2.putText(frame, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logging.info("Initializing RealityFrame…")

    state_manager = StateManager()
    camera        = CameraManager()
    tracker       = HandTracker()
    bbox_filter   = EMAFilter(alpha=0.25)
    effect_manager = EffectManager()          # default = "none"
    bg_model      = BackgroundModel()
    snap_detector = SnapDetector()
    disappear_fx  = DisappearEffect()
    clone_fx      = CloneEffect()

    if not camera.initialize():
        return

    pinch_duration = 0
    frame_count    = 0
    cached_results   = None
    cached_landmarks = []

    # Phase 5/6 state
    is_invisible = False
    clone_mode   = False

    # Sustained gesture hold counters (frames held)
    gesture_peace_hold = 0
    gesture_fist_hold  = 0
    gesture_palm_hold  = 0

    logging.info("Starting main loop. Press 'q' to exit.")

    while True:
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            break

        # ── POSITION 1: background model (every frame, first thing) ──
        bg_model.update(frame)

        state_manager.update()
        frame_count += 1

        # ── VISION PIPELINE (throttled) ──────────────────────────────
        if frame_count % TRACKING_INTERVAL == 0:
            cached_results, cached_landmarks = tracker.process(frame)

        results   = cached_results
        landmarks = cached_landmarks if cached_landmarks else []

        all_hand_coords = []
        for hand_lm in landmarks:
            coords = tracker.get_landmark_coords(
                hand_lm, config.CAMERA_WIDTH, config.CAMERA_HEIGHT
            )
            all_hand_coords.append(coords)

        # Gesture detection
        raw_bbox      = GestureRecognizer.get_frame_bbox(all_hand_coords)
        smoothed_bbox = bbox_filter.update(raw_bbox)

        # Short pinch (thumb+index) → cycle effect
        # Only fires when NOT in phase 5/6 mode
        raw_is_pinching = GestureRecognizer.is_pinching(all_hand_coords)
        if raw_is_pinching:
            pinch_duration += 1
        else:
            if 0 < pinch_duration < 20:
                if not clone_mode and not disappear_fx.is_invisible:
                    effect_manager.cycle_effect()
                    logging.info(f"Effect: {effect_manager.active_effect_name}")
            pinch_duration = 0

        # ── POSITION 2: Phase gesture detection (sustained → 100% reliable) ────
        # Each gesture must be held for HOLD_FRAMES consecutive frames to fire.
        # This eliminates false triggers from brief accidental poses.
        HOLD_FRAMES = 12   # ~0.4s at 30fps

        # Count how many hands are detected (need at least 1 for gestures)
        hand_count = len(all_hand_coords)

        # Gesture hold counters persist between frames (declared in startup below)
        # Peace sign (index + middle up, ring + pinky down) → DISAPPEAR
        peace_now = any(
            GestureRecognizer.detect_peace(hc) for hc in all_hand_coords
        ) if hand_count > 0 else False

        # Fist (all fingers down) → CLONE toggle
        fist_now = any(
            GestureRecognizer.detect_fist(hc) for hc in all_hand_coords
        ) if hand_count > 0 else False

        # Open palm (4+ fingers up) → REAPPEAR
        palm_now = GestureRecognizer.is_open_palm(all_hand_coords)

        # Only detect phase gestures when portal is active
        if state_manager.current_state == AppState.PORTAL_ACTIVE:

            # ─ Peace: disappear ───────────────────────────────────
            if peace_now:
                gesture_peace_hold += 1
            else:
                gesture_peace_hold = 0

            if gesture_peace_hold == HOLD_FRAMES:   # fire exactly once per hold
                if bg_model.is_ready() and not is_invisible and not clone_mode:
                    disappear_fx.trigger_disappear()
                    logging.info("PEACE → Disappear triggered")
                elif not bg_model.is_ready():
                    logging.info("PEACE ignored — step out of frame first [%d/30]",
                                 bg_model.frames_collected)

            # ─ Fist: toggle clone ──────────────────────────────────
            if fist_now:
                gesture_fist_hold += 1
            else:
                gesture_fist_hold = 0

            if gesture_fist_hold == HOLD_FRAMES:
                if clone_mode:
                    clone_fx.trigger_exit()
                    clone_mode = False
                    logging.info("FIST → Clone mode EXIT")
                elif bg_model.is_ready() and not is_invisible:
                    clone_mode = True
                    clone_fx.clear()
                    logging.info("FIST → Clone mode ACTIVE")

            # ─ Open palm: reappear ──────────────────────────────
            if palm_now:
                gesture_palm_hold += 1
            else:
                gesture_palm_hold = 0

            if gesture_palm_hold == HOLD_FRAMES:
                if is_invisible or disappear_fx.is_animating:
                    disappear_fx.trigger_reappear()
                    logging.info("OPEN PALM → Reappear triggered")

        else:
            # Reset all hold counters when portal closes
            gesture_peace_hold = 0
            gesture_fist_hold  = 0
            gesture_palm_hold  = 0

        # ── PORTAL STATE MACHINE ──────────────────────────────────────
        if state_manager.current_state == AppState.NORMAL:
            if smoothed_bbox is not None:
                state_manager.transition_to(AppState.PORTAL_ACTIVE)

        elif state_manager.current_state == AppState.PORTAL_ACTIVE:
            if smoothed_bbox is None:
                state_manager.transition_to(AppState.NORMAL)
                state_manager.locked_bbox = None
                # Reset phase effects when portal closes
                clone_mode   = False
                is_invisible = False
            else:
                x_min, y_min, x_max, y_max = smoothed_bbox
                max_w = int(config.CAMERA_WIDTH  * 0.85)
                max_h = int(config.CAMERA_HEIGHT * 0.85)
                if (x_max - x_min) > max_w:
                    cx = (x_min + x_max) // 2
                    x_min, x_max = cx - max_w // 2, cx + max_w // 2
                if (y_max - y_min) > max_h:
                    cy = (y_min + y_max) // 2
                    y_min, y_max = cy - max_h // 2, cy + max_h // 2
                state_manager.locked_bbox = (x_min, y_min, x_max, y_max)

        # ── POSITION 3: effect rendering ──────────────────────────────
        if (state_manager.current_state == AppState.PORTAL_ACTIVE
                and state_manager.locked_bbox is not None
                and bg_model.is_ready()):

            x_min, y_min, x_max, y_max = state_manager.locked_bbox
            x_min = max(0, min(x_min, config.CAMERA_WIDTH  - 1))
            y_min = max(0, min(y_min, config.CAMERA_HEIGHT - 1))
            x_max = max(0, min(x_max, config.CAMERA_WIDTH))
            y_max = max(0, min(y_max, config.CAMERA_HEIGHT))

            if x_max > x_min and y_max > y_min:
                roi     = frame[y_min:y_max, x_min:x_max]
                bg_crop = bg_model.get()[y_min:y_max, x_min:x_max]
                ts_ms   = int(time.time() * 1000)

                if clone_mode or clone_fx.is_exiting:
                    # DisappearEffect runs to refresh last_mask only
                    disappear_fx.process(roi, bg_crop, ts_ms)
                    person_mask = disappear_fx.last_mask
                    out = clone_fx.process(roi, bg_crop, person_mask)
                    is_invisible = False

                elif disappear_fx.is_invisible or disappear_fx.is_animating:
                    out = disappear_fx.process(roi, bg_crop, ts_ms)
                    is_invisible = disappear_fx.is_invisible

                else:
                    out = effect_manager.process(roi)
                    is_invisible = False

                frame[y_min:y_max, x_min:x_max] = out

        elif not bg_model.is_ready():
            _draw_bg_capture_overlay(frame, bg_model.frames_collected,
                                     BackgroundModel.CAPTURE_FRAMES)

        # ── POSITION 3b: fall-through for portal not active but bg ready ──
        elif (state_manager.current_state == AppState.PORTAL_ACTIVE
              and state_manager.locked_bbox is not None
              and not bg_model.is_ready()):
            _draw_bg_capture_overlay(frame, bg_model.frames_collected,
                                     BackgroundModel.CAPTURE_FRAMES)

        # ── RENDERING OVERLAYS ────────────────────────────────────────
        if all_hand_coords:
            Renderer.draw_minimal_hands(frame, all_hand_coords)

        if state_manager.current_state == AppState.PORTAL_ACTIVE and state_manager.locked_bbox:
            Renderer.draw_portal_edge(frame, state_manager.locked_bbox)

        Renderer.draw_ui(frame, state_manager.current_state.name,
                         effect_manager.active_effect_name)

        # ── POSITION 4: phase HUD ─────────────────────────────────────
        _draw_phase_hud(frame, clone_mode, is_invisible,
                        state_manager.locked_bbox)

        cv2.imshow("RealityFrame", frame)

        # ── KEYBOARD SHORTCUTS ────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            effect_manager.switch_effect("none")
        elif key == ord('2'):
            effect_manager.switch_effect("vintage")
        elif key == ord('3'):
            effect_manager.switch_effect("ghost")
        elif key == ord('4'):
            effect_manager.switch_effect("thermal")
        elif key == ord('5'):
            effect_manager.switch_effect("sketch")
        # ── POSITION 5: debug keys for Phase 5/6 ─────────────────────
        elif key == ord('6'):
            disappear_fx.trigger_disappear()
        elif key == ord('7'):
            clone_mode = True
            clone_fx.clear()
        elif key == ord('8'):
            disappear_fx.trigger_reappear()
            clone_mode = False

    # ── Cleanup ───────────────────────────────────────────────────────
    tracker.close()
    disappear_fx.close()
    camera.release()
    cv2.destroyAllWindows()
    logging.info("RealityFrame closed cleanly.")


if __name__ == "__main__":
    main()
