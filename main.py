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
from graphics.renderer  import Renderer
from effects.effect_manager import EffectManager
from effects.clone      import CloneEffect

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

TRACKING_INTERVAL = 2


def _draw_bg_capture_overlay(frame: np.ndarray, collected: int, total: int):
    """Draws an instruction overlay while the background model is collecting."""
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 70), (20, 20, 20), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)

    msg = f"Step OUT of frame — building background model  [{collected} / {total}]"
    cv2.putText(frame, msg, (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 255), 1, cv2.LINE_AA)


def _draw_phase_hud(frame: np.ndarray, bbox):
    """Draws mode label inside/near the portal box + gesture hint at bottom."""
    h, w = frame.shape[:2]

    hint = "L-FRAME=open portal   PINCH=cycle themes (including disappear)"
    cv2.putText(frame, hint, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)


def main():
    logging.info("Initializing RealityFrame…")

    state_manager = StateManager()
    camera        = CameraManager()
    tracker       = HandTracker()
    bbox_filter   = EMAFilter(alpha=0.8)
    effect_manager = EffectManager()
    bg_model      = BackgroundModel()
    clone_fx      = CloneEffect()

    if not camera.initialize():
        return

    was_pinching   = False
    frame_count    = 0
    cached_results   = None
    cached_landmarks = []

    clone_mode = False
    gesture_fist_hold = 0

    is_recording = False
    video_writer = None
    last_record_time = 0.0
    RECORD_FPS = 30.0
    RECORD_FRAME_TIME = 1.0 / RECORD_FPS

    logging.info("Starting main loop. Press 'q' to exit.")

    while True:
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            break


        bg_model.update(frame)

        state_manager.update()
        frame_count += 1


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

        raw_bbox      = GestureRecognizer.get_frame_bbox(all_hand_coords)
        smoothed_bbox = bbox_filter.update(raw_bbox)

        raw_is_pinching = GestureRecognizer.is_pinching(all_hand_coords)
        if raw_is_pinching and not was_pinching:
            effect_manager.cycle_effect()
            logging.info(f"Effect: {effect_manager.active_effect_name}")
        was_pinching = raw_is_pinching

        hand_mask = np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH), dtype=np.uint8)
        for coords in all_hand_coords:
            if len(coords) > 0:
                hull = cv2.convexHull(np.array(coords, dtype=np.int32))
                cv2.fillConvexPoly(hand_mask, hull, 255)

        is_framing = raw_bbox is not None


        hand_count = len(all_hand_coords)
        fist_now = any(
            GestureRecognizer.detect_fist(hc) for hc in all_hand_coords
        ) if hand_count > 0 else False

        if fist_now and not is_framing:
            gesture_fist_hold += 1
        else:
            gesture_fist_hold = 0

        HOLD_FRAMES = 8
        if gesture_fist_hold == HOLD_FRAMES:
            if clone_mode:
                clone_fx.trigger_exit()
                clone_mode = False
                logging.info("FIST → Clone mode EXIT")
            elif bg_model.is_ready():
                clone_mode = True
                clone_fx.clear()
                logging.info("FIST → Clone mode ACTIVE")


        if state_manager.current_state == AppState.NORMAL:
            if smoothed_bbox is not None:
                state_manager.transition_to(AppState.PORTAL_ACTIVE)

        elif state_manager.current_state == AppState.PORTAL_ACTIVE:
            if smoothed_bbox is None:
                state_manager.transition_to(AppState.NORMAL)
                state_manager.locked_bbox = None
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


        if bg_model.is_ready():
            if state_manager.current_state == AppState.PORTAL_ACTIVE and state_manager.locked_bbox is not None:
                x_min, y_min, x_max, y_max = state_manager.locked_bbox
                draw_portal = True
            else:
                x_min, y_min, x_max, y_max = 0, 0, config.CAMERA_WIDTH, config.CAMERA_HEIGHT
                draw_portal = False

            x_min = max(0, min(x_min, config.CAMERA_WIDTH  - 1))
            y_min = max(0, min(y_min, config.CAMERA_HEIGHT - 1))
            x_max = max(0, min(x_max, config.CAMERA_WIDTH))
            y_max = max(0, min(y_max, config.CAMERA_HEIGHT))

            if x_max > x_min and y_max > y_min:
                roi     = frame[y_min:y_max, x_min:x_max]
                bg_crop = bg_model.get()[y_min:y_max, x_min:x_max]

                if draw_portal:
                    out = effect_manager.process(roi, bg_crop=bg_crop)
                else:
                    out = roi.copy()

                if clone_mode or clone_fx.is_exiting:
                    if not draw_portal:
                        out = clone_fx.process(roi, bg_crop)

                if "disappear" in (effect_manager.active_effect_name, effect_manager.previous_effect_name):
                    h_mask = hand_mask[y_min:y_max, x_min:x_max]
                    h_mask = cv2.GaussianBlur(h_mask, (11, 11), 0)
                    h_mask_f = (h_mask / 255.0)[..., None]
                    out = (roi.astype(np.float32) * h_mask_f + out.astype(np.float32) * (1.0 - h_mask_f)).astype(np.uint8)

                frame[y_min:y_max, x_min:x_max] = out

        elif not bg_model.is_ready():
            _draw_bg_capture_overlay(frame, bg_model.frames_collected,
                                     BackgroundModel.CAPTURE_FRAMES)


        if all_hand_coords:
            Renderer.draw_minimal_hands(frame, all_hand_coords)

        if state_manager.current_state == AppState.PORTAL_ACTIVE and state_manager.locked_bbox:
            Renderer.draw_portal_edge(frame, state_manager.locked_bbox)

        Renderer.draw_ui(frame, state_manager.current_state.name,
                         effect_manager.active_effect_name)


        _draw_phase_hud(frame, state_manager.locked_bbox)


        if is_recording and video_writer is not None:
            current_t = time.time()
            if last_record_time == 0.0:
                video_writer.write(frame)
                last_record_time = current_t
            else:
                elapsed = current_t - last_record_time
                frames_to_write = int(elapsed / RECORD_FRAME_TIME)
                
                for _ in range(frames_to_write):
                    video_writer.write(frame)
                    
                if frames_to_write > 0:
                    last_record_time += frames_to_write * RECORD_FRAME_TIME
            
            if (frame_count // 15) % 2 == 0:
                cv2.circle(frame, (config.CAMERA_WIDTH - 30, 30), 8, (0, 0, 255), -1)
                cv2.putText(frame, "REC", (config.CAMERA_WIDTH - 75, 35), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("RealityFrame", frame)


        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            effect_manager.switch_effect("normal")
        elif key == ord('2'):
            effect_manager.switch_effect("vintage")
        elif key == ord('3'):
            effect_manager.switch_effect("ghost")
        elif key == ord('4'):
            effect_manager.switch_effect("thermal")
        elif key == ord('5'):
            effect_manager.switch_effect("sketch")
        elif key == ord('r'):
            if not is_recording:
                filename = f"RealityFrame_Recording_{int(time.time())}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(filename, fourcc, 30.0, (config.CAMERA_WIDTH, config.CAMERA_HEIGHT))
                if not video_writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    filename = filename.replace('.mp4', '.avi')
                    video_writer = cv2.VideoWriter(filename, fourcc, 30.0, (config.CAMERA_WIDTH, config.CAMERA_HEIGHT))
                is_recording = True
                last_record_time = 0.0
                logging.info(f"Started recording to {filename}")
            else:
                is_recording = False
                video_writer.release()
                video_writer = None
                logging.info("Stopped recording")


    tracker.close()
    clone_fx.close()
    if video_writer is not None:
        video_writer.release()
    camera.release()
    cv2.destroyAllWindows()
    logging.info("RealityFrame closed cleanly.")


if __name__ == "__main__":
    main()
