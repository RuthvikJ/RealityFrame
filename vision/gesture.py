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
                
                # Dynamic threshold: ~25% of the wrist-to-knuckle distance (Requires a deliberate pinch)
                dynamic_threshold = hand_size * 0.25
                
                thumb = coords[4]
                index = coords[8]
                dist = math.hypot(thumb[0] - index[0], thumb[1] - index[1])
                
                if dist < dynamic_threshold:
                    return True
        return False

    @staticmethod
    def detect_index_finger(hand_coords: List[Tuple[int, int]]) -> bool:
        """Detects just the index finger extended (others folded, including thumb)."""
        if len(hand_coords) < 21: return False
        
        index_ext = hand_coords[8][1] < hand_coords[6][1]
        middle_folded = hand_coords[12][1] > hand_coords[10][1]
        ring_folded = hand_coords[16][1] > hand_coords[14][1]
        pinky_folded = hand_coords[20][1] > hand_coords[18][1]
        
        # Ensure thumb is NOT extended out (differentiates Index gesture from L-shape)
        thumb_dist = math.hypot(hand_coords[4][0] - hand_coords[5][0], hand_coords[4][1] - hand_coords[5][1])
        hand_size = math.hypot(hand_coords[0][0] - hand_coords[5][0], hand_coords[0][1] - hand_coords[5][1])
        thumb_folded = thumb_dist < hand_size * 0.9  # Safe margin (an L-shape is > 1.2)
        
        # Explicitly ensure it's not a Pinch gesture (thumb and index MUST be separated)
        thumb_index_dist = math.hypot(hand_coords[4][0] - hand_coords[8][0], hand_coords[4][1] - hand_coords[8][1])
        not_pinching = thumb_index_dist > hand_size * 0.5
        
        return index_ext and middle_folded and ring_folded and pinky_folded and thumb_folded and not_pinching
        
    @staticmethod
    def detect_fist(hand_coords: List[Tuple[int, int]]) -> bool:
        if len(hand_coords) < 21: return False
        
        # A rotation-invariant check: if a finger is folded into a fist, 
        # its tip will be CLOSER to the wrist than its knuckle (MCP) is.
        folded_fingers = 0
        wrist = hand_coords[0]
        
        # Helper to get distance to wrist
        def dist_to_wrist(pt):
            return math.hypot(pt[0] - wrist[0], pt[1] - wrist[1])

        # Index (tip 8, mcp 5)
        if dist_to_wrist(hand_coords[8]) < dist_to_wrist(hand_coords[5]): folded_fingers += 1
        # Middle (tip 12, mcp 9)
        if dist_to_wrist(hand_coords[12]) < dist_to_wrist(hand_coords[9]): folded_fingers += 1
        # Ring (tip 16, mcp 13)
        if dist_to_wrist(hand_coords[16]) < dist_to_wrist(hand_coords[13]): folded_fingers += 1
        # Pinky (tip 20, mcp 17)
        if dist_to_wrist(hand_coords[20]) < dist_to_wrist(hand_coords[17]): folded_fingers += 1
        
        # If all 4 fingers are tightly folded into the palm, it's a fist
        return folded_fingers >= 4

    @staticmethod
    def is_open_palm(all_hand_coords: List[List[Tuple[int, int]]]) -> bool:
        """
        Returns True if ANY detected hand shows an open palm.
        """
        for coords in all_hand_coords:
            if len(coords) < 21:
                continue
            
            extended_fingers = 0
            if coords[8][1] < coords[6][1]: extended_fingers += 1
            if coords[12][1] < coords[10][1]: extended_fingers += 1
            if coords[16][1] < coords[14][1]: extended_fingers += 1
            if coords[20][1] < coords[18][1]: extended_fingers += 1
            
            if extended_fingers >= 4:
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
