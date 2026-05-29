import cv2
import numpy as np
from core.state import StateManager, AppState
from effects.effect_manager import EffectManager

def test_effects():
    manager = EffectManager()
    dummy_roi = np.zeros((100, 100, 3), dtype=np.uint8)
    
    try:
        manager.switch_effect("anime")
        res = manager.process(dummy_roi)
        print("Anime OK, shape:", res.shape, "dtype:", res.dtype)
    except Exception as e:
        print("Anime Error:", e)
        
    try:
        manager.switch_effect("cyberpunk")
        res = manager.process(dummy_roi)
        print("Cyberpunk OK, shape:", res.shape, "dtype:", res.dtype)
    except Exception as e:
        print("Cyberpunk Error:", e)
        
    try:
        manager.switch_effect("ghost")
        res = manager.process(dummy_roi)
        print("Ghost OK, shape:", res.shape, "dtype:", res.dtype)
    except Exception as e:
        print("Ghost Error:", e)

if __name__ == "__main__":
    test_effects()
