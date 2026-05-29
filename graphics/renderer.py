import cv2
from core.config import config
from typing import List, Tuple

class Renderer:
    @staticmethod
    def draw_ui(frame, state_name: str, effect_name: str):
        """Draws elegant, readable UI text with subtle drop shadows."""
        text = f"State: {state_name} | Theme: {effect_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        pos = (30, 40)
        
        # White shadow so text pops on any background
        cv2.putText(frame, text, (pos[0]+1, pos[1]+1), font, scale, (255, 255, 255), thickness+1, cv2.LINE_AA)
        # Pure black main text
        cv2.putText(frame, text, pos, font, scale, config.COLOR_TEXT, thickness, cv2.LINE_AA)

    @staticmethod
    def draw_minimal_hands(frame, all_hand_coords: List[List[Tuple[int, int]]]):
        """Draws the full thin white skeleton — cinematic minimal style."""
        for coords in all_hand_coords:
            if len(coords) < 21: continue
            
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
                (0, 5), (5, 6), (6, 7), (7, 8),         # Index
                (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
                (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
                (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
                (0, 17)                                  # Palm base
            ]
            
            for start_idx, end_idx in connections:
                if start_idx < len(coords) and end_idx < len(coords):
                    cv2.line(
                        frame,
                        coords[start_idx],
                        coords[end_idx],
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA
                    )

    @staticmethod
    def draw_portal_edge(frame, bbox: Tuple[int, int, int, int]):
        """Draws the cinematic portal frame — corner anchors in amber, platinum edge."""
        x_min, y_min, x_max, y_max = bbox

        # Core Edge (bright platinum/white)
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), config.COLOR_FRAME, 1, cv2.LINE_AA)

        # Outer depth shadow
        cv2.rectangle(frame, (x_min-2, y_min-2), (x_max+2, y_max+2), config.COLOR_MUTED, 1, cv2.LINE_AA)

        # Corner anchors — amber gold, cinematic framing
        corner_length = max(15, int(min(x_max - x_min, y_max - y_min) * 0.1))
        thickness = 2
        color = config.COLOR_LOCKED

        # Top-Left
        cv2.line(frame, (x_min, y_min), (x_min + corner_length, y_min), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x_min, y_min), (x_min, y_min + corner_length), color, thickness, cv2.LINE_AA)
        # Top-Right
        cv2.line(frame, (x_max, y_min), (x_max - corner_length, y_min), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x_max, y_min), (x_max, y_min + corner_length), color, thickness, cv2.LINE_AA)
        # Bottom-Left
        cv2.line(frame, (x_min, y_max), (x_min + corner_length, y_max), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x_min, y_max), (x_min, y_max - corner_length), color, thickness, cv2.LINE_AA)
        # Bottom-Right
        cv2.line(frame, (x_max, y_max), (x_max - corner_length, y_max), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x_max, y_max), (x_max, y_max - corner_length), color, thickness, cv2.LINE_AA)
