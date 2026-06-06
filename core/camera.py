import cv2
import logging
from .config import config

class CameraManager:
    def __init__(self):
        self.cap = None
        self.width = config.CAMERA_WIDTH
        self.height = config.CAMERA_HEIGHT
        
    def initialize(self) -> bool:
        """Initializes the webcam with configured settings."""
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
        
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not self.cap.isOpened():
            logging.error("Failed to open camera.")
            return False
            
        return True
        
    def read_frame(self):
        """Reads and mirrors a frame from the webcam."""
        if not self.cap:
            return False, None
            
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
        return ret, frame
        
    def release(self):
        """Releases the camera resources."""
        if self.cap:
            self.cap.release()
