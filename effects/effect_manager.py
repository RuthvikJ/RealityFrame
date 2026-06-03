import numpy as np
import cv2
from typing import Dict
from .base_effect import BaseEffect
from .sketch import SketchEffect
from .thermal import ThermalEffect
from .ghost import GhostEffect
from .vintage import VintageEffect


class EffectManager:
    """
    Exactly 4 realities: none, sketch, thermal, ghost, vintage.
    Smooth 10-frame crossfade transition on every switch.
    """

    def __init__(self):
        self.effects: Dict[str, BaseEffect] = {
            "normal":  None,
            "vintage": VintageEffect(),
            "ghost":   GhostEffect(),
            "thermal": ThermalEffect(),
            "sketch":  SketchEffect(),
            "disappear": None,  # Special case handled directly
        }
        self.active_effect_name = "normal"      # Default: raw camera
        self.previous_effect_name = None
        self.transition_alpha = 1.0
        self.transition_speed = 0.1           # ~10 frames


    def switch_effect(self, name: str):
        if name in self.effects and name != self.active_effect_name:
            self.previous_effect_name = self.active_effect_name
            self.active_effect_name = name
            self.transition_alpha = 0.0

    def cycle_effect(self, direction: int = 1):
        keys = list(self.effects.keys())
        idx = keys.index(self.active_effect_name)
        self.switch_effect(keys[(idx + direction) % len(keys)])

    def apply_full(self, frame: np.ndarray) -> np.ndarray:
        """Apply active effect to full-frame copy (used by rectangular ROI composite)."""
        effect = self.effects.get(self.active_effect_name)
        return frame.copy() if effect is None else effect.process(frame.copy())

    def process(self, roi: np.ndarray, bg_crop: np.ndarray = None) -> np.ndarray:
        """Apply effect to ROI with smooth crossfade transition."""
        if self.transition_alpha < 1.0:
            self.transition_alpha = min(1.0, self.transition_alpha + self.transition_speed)

        if self.active_effect_name == "disappear" and bg_crop is not None:
            new_roi = bg_crop.copy()
        else:
            effect = self.effects.get(self.active_effect_name)
            new_roi = roi.copy() if effect is None else effect.process(roi.copy())

        if self.transition_alpha < 1.0 and self.previous_effect_name:
            if self.previous_effect_name == "disappear" and bg_crop is not None:
                old_roi = bg_crop.copy()
            else:
                prev = self.effects.get(self.previous_effect_name)
                old_roi = roi.copy() if prev is None else prev.process(roi.copy())
            return cv2.addWeighted(new_roi, self.transition_alpha,
                                   old_roi, 1.0 - self.transition_alpha, 0)

        return new_roi
