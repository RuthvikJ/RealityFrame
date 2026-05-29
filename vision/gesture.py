import math
from typing import List, Tuple, Optional

class GestureRecognizer:
    @staticmethod
    def is_pinching(all_hand_coords: List[List[Tuple[int, int]]]) -> bool:
        """
        Detects if either hand is performing a pinch in a depth-invariant way.
        It uses the user's hand size to scale the distance threshold.
        """
        for coords in all_hand_coords:
            if len(coords) > 8:
                wrist = coords[0]
                index_mcp = coords[5]
                # Depth-invariant baseline: physical distance from wrist to index knuckle
                hand_size = math.hypot(wrist[0] - index_mcp[0], wrist[1] - index_mcp[1])
                
                # Dynamic threshold: ~60% of the wrist-to-knuckle distance (Highly forgiving)
                dynamic_threshold = hand_size * 0.6
                
                thumb = coords[4]
                index = coords[8]
                dist = math.hypot(thumb[0] - index[0], thumb[1] - index[1])
                
                if dist < dynamic_threshold:
                    return True
        return False

    @staticmethod
    def _is_finger_extended(wrist, tip, pip) -> bool:
        """Helper to determine if a finger is extended based on relative distance to wrist."""
        dist_tip = math.hypot(wrist[0] - tip[0], wrist[1] - tip[1])
        dist_pip = math.hypot(wrist[0] - pip[0], wrist[1] - pip[1])
        return dist_tip > dist_pip * 1.15

    @staticmethod
    def detect_peace(hand_coords: List[Tuple[int, int]]) -> bool:
        """Detects a 'Peace' sign (Index and Middle extended, Ring and Pinky folded)."""
        if len(hand_coords) < 21: return False
        wrist = hand_coords[0]
        
        index_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[8], hand_coords[6])
        middle_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[12], hand_coords[10])
        ring_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[16], hand_coords[14])
        pinky_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[20], hand_coords[18])
        
        return index_ext and middle_ext and not ring_ext and not pinky_ext
        
    @staticmethod
    def detect_fist(hand_coords: List[Tuple[int, int]]) -> bool:
        if len(hand_coords) < 21: return False
        wrist = hand_coords[0]
        index_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[8], hand_coords[6])
        middle_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[12], hand_coords[10])
        ring_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[16], hand_coords[14])
        pinky_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[20], hand_coords[18])
        
        return not index_ext and not middle_ext and not ring_ext and not pinky_ext
        
    @staticmethod
    def detect_open_hand(hand_coords: List[Tuple[int, int]]) -> bool:
        """Detects an open hand (all four main fingers extended)."""
        if len(hand_coords) < 21: return False
        wrist = hand_coords[0]
        index_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[8], hand_coords[6])
        middle_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[12], hand_coords[10])
        ring_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[16], hand_coords[14])
        pinky_ext = GestureRecognizer._is_finger_extended(wrist, hand_coords[20], hand_coords[18])
        
        return index_ext and middle_ext and ring_ext and pinky_ext

    @staticmethod
    def is_open_palm(all_hand_coords: List[List[Tuple[int, int]]]) -> bool:
        """
        Returns True if ANY detected hand shows an open palm.
        Extended = fingertip pixel-y < PIP pixel-y (y increases downward,
        so smaller y = higher on screen = finger pointing up).
        Requires at least 4 of 5 fingers extended to avoid false triggers.

        Landmark pairs checked (tip, pip):
          Thumb  : (4, 3)
          Index  : (8, 6)
          Middle : (12, 10)
          Ring   : (16, 14)
          Pinky  : (20, 18)
        """
        TIP_PIP = [(4, 3), (8, 6), (12, 10), (16, 14), (20, 18)]
        for coords in all_hand_coords:
            if len(coords) < 21:
                continue
            extended = sum(
                1 for tip_i, pip_i in TIP_PIP
                if coords[tip_i][1] < coords[pip_i][1]
            )
            if extended >= 4:
                return True
        return False

    @staticmethod
    def get_frame_bbox(all_hand_coords: List[List[Tuple[int, int]]]) -> Optional[Tuple[int, int, int, int]]:
        """
        Detects if the user is making a photographer's frame with two hands.
        Returns the bounding box (x_min, y_min, x_max, y_max) if detected, else None.
        """
        # Require exactly two hands for a frame
        if len(all_hand_coords) != 2:
            return None
            
        hand1 = all_hand_coords[0]
        hand2 = all_hand_coords[1]
        
        # Extract Thumbs (landmark 4) and Index fingertips (landmark 8)
        pts = [
            hand1[4], hand1[8],
            hand2[4], hand2[8]
        ]
        
        # Calculate the bounding box of these four points
        x_coords = [p[0] for p in pts]
        y_coords = [p[1] for p in pts]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # Basic validation: ensure the frame isn't too small (prevents glitchy tiny boxes)
        width = x_max - x_min
        height = y_max - y_min
        
        if width < 100 or height < 100:
            return None
            
        return (x_min, y_min, x_max, y_max)
