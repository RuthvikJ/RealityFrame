import dataclasses

@dataclasses.dataclass
class Config:
    # Camera settings
    CAMERA_INDEX: int = 0
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    TARGET_FPS: int = 60
    
    # Aesthetics (Cinematic Platinum & Bright Amber Theme)
    COLOR_FRAME: tuple[int, int, int] = (245, 245, 245)      # Bright pure platinum/white (BGR)
    COLOR_LOCKED: tuple[int, int, int] = (80, 190, 255)      # Bright Cinematic Golden Amber (BGR)
    COLOR_TEXT: tuple[int, int, int] = (0, 0, 0)             # Pure Black for max contrast text
    COLOR_MUTED: tuple[int, int, int] = (160, 160, 160)      # Mid-grey for muted palm connections
    THICKNESS_THIN: int = 1
    THICKNESS_NORMAL: int = 2
    
    # Interaction thresholds
    PINCH_THRESHOLD: float = 0.05
    FRAME_DWELL_FRAMES: int = 15  # frames to hold pinch to lock

config = Config()
