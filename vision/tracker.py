import cv2
import mediapipe as mp
from typing import List, Tuple, Any

class HandTracker:
    def __init__(self, max_hands=2, detection_confidence=0.7, tracking_confidence=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
    def process(self, frame: Any) -> Tuple[Any, List[Any]]:
        """
        Process the frame and return the raw results and list of hand landmarks.
        """
        # MediaPipe requires RGB images
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        landmarks = []
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks
            
        return results, landmarks
        
    def get_landmark_coords(self, hand_landmarks, width: int, height: int) -> List[Tuple[int, int]]:
        """Convert normalized landmarks to pixel coordinates."""
        coords = []
        for lm in hand_landmarks.landmark:
            cx, cy = int(lm.x * width), int(lm.y * height)
            coords.append((cx, cy))
        return coords
        
    def get_hands_by_side(self, results, width: int, height: int):
        """
        Returns (left_coords, right_coords) as pixel coordinate lists.
        Accounts for mirrored camera: MediaPipe 'Left' label = actual right hand.
        Returns None for a side if that hand is not detected.
        """
        left_coords = None
        right_coords = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_lm, handedness in zip(results.multi_hand_landmarks,
                                           results.multi_handedness):
                label = handedness.classification[0].label
                coords = self.get_landmark_coords(hand_lm, width, height)
                # Frame is flipped, so MediaPipe 'Left' = actual right hand
                if label == "Left":
                    right_coords = coords
                else:
                    left_coords = coords

        return left_coords, right_coords

    def close(self):
        self.hands.close()
