import cv2
import numpy as np
from core.state import StateManager, AppState
from effects.effect_manager import EffectManager
from vision.gesture import GestureRecognizer

def test_state_machine():
    state_manager = StateManager()
    state_manager.current_state = AppState.PORTRAIT_MODE
    state_manager.locked_bbox = (10, 10, 50, 50)
    
    # Simulate a hand
    all_hand_coords = [[(i, i) for i in range(21)]]
    
    hand = all_hand_coords[0]
    try:
        res = GestureRecognizer.detect_peace(hand)
        print("detect_peace OK:", res)
    except Exception as e:
        print("detect_peace Error:", e)

if __name__ == "__main__":
    test_state_machine()
