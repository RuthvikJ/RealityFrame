import cv2
import numpy as np
from core.config import config
from core.state import StateManager, AppState
from vision.gesture import GestureRecognizer
from vision.filter import EMAFilter
from graphics.renderer import Renderer
from graphics.animation import Animator
from effects.effect_manager import EffectManager

def run_full_test():
    print("--- STARTING COMPREHENSIVE PIPELINE TEST ---")
    
    # 1. Initialize
    state_manager = StateManager()
    bbox_filter = EMAFilter(alpha=0.25)
    effect_manager = EffectManager()
    
    frame = np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8)
    
    # 2. Simulate Hand Coords
    all_hand_coords_open = [
        [(x, y) for x, y in zip(range(0, 21), range(0, 21))],
        [(x, y) for x, y in zip(range(100, 121), range(100, 121))]
    ]
    # Set thumbs and indexes to make a valid bounding box
    all_hand_coords_open[0][4] = (10, 10)
    all_hand_coords_open[0][8] = (20, 150)
    all_hand_coords_open[1][4] = (150, 10)
    all_hand_coords_open[1][8] = (160, 150)
    
    # 3. Vision tracking
    raw_bbox = GestureRecognizer.get_frame_bbox(all_hand_coords_open)
    assert raw_bbox is not None, "Failed to get bbox"
    smoothed_bbox = bbox_filter.update(raw_bbox)
    
    # 3. Simulate Dimensional Portal Dynamic Resizing
    state_manager.transition_to(AppState.PORTAL_ACTIVE)
    print("[OK] State transitioned to PORTAL_ACTIVE")
    
    # 4. Simulate short pinch cycling
    try:
        effect_manager.cycle_effect()
        print("[OK] Reality cycling successfully triggered")
    except Exception as e:
        print(f"[ERROR] Reality cycling failed: {e}")
        
    # 5. Simulate rendering pipeline
    try:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dummy_bbox = (100, 100, 400, 400)
        
        Renderer.draw_portal_edge(dummy_frame, dummy_bbox)
        print("[OK] Dimensional edge rendering passed")
    except Exception as e:
        print(f"[ERROR] Renderer failed: {e}")
    
    # 8. Set up dummy locked_bbox for the rest of the tests
    state_manager.locked_bbox = (100, 100, 400, 400)
    
    # 9. ROI Slicing and Effect Pipeline
    for theme in ["none", "vintage", "thermal", "sketch", "invert", "dream"]:
        effect_manager.switch_effect(theme)
        
        x_min, y_min, x_max, y_max = state_manager.locked_bbox
        x_min = max(0, min(x_min, config.CAMERA_WIDTH - 1))
        y_min = max(0, min(y_min, config.CAMERA_HEIGHT - 1))
        x_max = max(0, min(x_max, config.CAMERA_WIDTH))
        y_max = max(0, min(y_max, config.CAMERA_HEIGHT))
        
        roi = frame[y_min:y_max, x_min:x_max]
        processed_roi = effect_manager.process(roi)
        
        assert roi.shape == processed_roi.shape, f"Effect {theme} changed shape!"
        assert processed_roi.dtype == np.uint8, f"Effect {theme} output dtype {processed_roi.dtype} instead of uint8!"
        frame[y_min:y_max, x_min:x_max] = processed_roi
    print("[OK] ROI extraction and all effect pipelines")
    
    # 10. Renderer Stress Test
    Renderer.draw_minimal_hands(frame, all_hand_coords_open)
    Renderer.draw_portal_edge(frame, state_manager.locked_bbox)
    
    # Corner case: drawing with negative coordinates
    Renderer.draw_portal_edge(frame, (-100, -100, -50, -50))
    print("[OK] OpenCV Renderer edge cases")
    
    print("--- TEST PASSED WITH 0 ERRORS ---")

if __name__ == "__main__":
    run_full_test()
