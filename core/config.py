import dataclasses

@dataclasses.dataclass
class Config:
    CAMERA_INDEX: int = 0
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    TARGET_FPS: int = 60
    
    COLOR_FRAME: tuple[int, int, int] = (245, 245, 245)
    COLOR_LOCKED: tuple[int, int, int] = (80, 190, 255)
    COLOR_TEXT: tuple[int, int, int] = (0, 0, 0)
    COLOR_MUTED: tuple[int, int, int] = (160, 160, 160)
    THICKNESS_THIN: int = 1
    THICKNESS_NORMAL: int = 2
    
    PINCH_THRESHOLD: float = 0.05
    FRAME_DWELL_FRAMES: int = 15

config = Config()
