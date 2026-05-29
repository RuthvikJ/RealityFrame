from enum import Enum, auto
from typing import Tuple

class AppState(Enum):
    NORMAL = auto()
    PORTAL_ACTIVE = auto()
    # Reserved for future premium modes
    PORTRAIT_MODE = auto()

class StateManager:
    def __init__(self):
        self.current_state = AppState.NORMAL
        self.previous_state = AppState.NORMAL
        self.frames_in_state = 0
        self.locked_bbox = None
        
    def lock_frame(self, bbox: Tuple[int, int, int, int]):
        self.locked_bbox = bbox
        
    def transition_to(self, new_state: AppState):
        """Transition to a new state and reset the frame counter."""
        if self.current_state != new_state:
            self.previous_state = self.current_state
            self.current_state = new_state
            self.frames_in_state = 0
            
    def update(self):
        """Called every frame to update state duration."""
        self.frames_in_state += 1
