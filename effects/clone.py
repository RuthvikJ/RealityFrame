import cv2
import numpy as np
from collections import deque

import mediapipe as mp
import threading
import time
import os

class CloneEffect:
    """
    Spatial Clone Effect using Threaded AI Segmentation.
    Guarantees 100% absolute, solid clones using MediaPipe Selfie Segmenter, 
    but runs the heavy AI on a background thread so the camera stays at a buttery smooth 30fps.
    """
    def __init__(self):
        self._active   = False
        self._exiting  = False
        self._exit_t   = 0.0           # 1.0 → 0.0 over 15 frames
        self._exit_spd = 1.0 / 15.0
        self.offset_x  = 400           # greatly increased spacing left and right
        
        # 1. Initialize MediaPipe Segmenter
        # Workaround for MediaPipe's broken Windows path joining: load into memory first
        model_path = os.path.abspath('models/selfie_multiclass_256x256.tflite')
        with open(model_path, 'rb') as f:
            model_data = f.read()
            
        base_options = mp.tasks.BaseOptions(model_asset_buffer=model_data)
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_category_mask=True
        )
        self.segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)

        # 2. Asynchronous Background Thread for Zero-Lag Inference
        self.latest_mask = None
        self._frame_to_process = None
        self._running = True
        self._thread = threading.Thread(target=self._segmentation_worker, daemon=True)
        self._thread.start()

    def _segmentation_worker(self):
        """Runs continuously in the background, updating the mask as fast as the CPU allows."""
        while self._running:
            if self._frame_to_process is not None:
                frame = self._frame_to_process
                self._frame_to_process = None
                
                h, w = frame.shape[:2]
                
                # Downscale for ultra-fast inference
                small_img = cv2.resize(frame, (256, 256))
                
                # Convert BGR to RGB for MediaPipe
                small_img_rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_img_rgb)
                
                # Run heavy AI inference (main thread is NOT blocked!)
                result = self.segmenter.segment(mp_image)
                category_mask = result.category_mask.numpy_view()
                
                # Category > 0 is the person/features
                mask_256 = np.where(category_mask > 0, 255, 0).astype(np.uint8)
                
                # Upscale back to full resolution
                full_mask = cv2.resize(mask_256, (w, h), interpolation=cv2.INTER_LINEAR)
                _, final_mask = cv2.threshold(full_mask, 127, 255, cv2.THRESH_BINARY)
                
                self.latest_mask = final_mask
            else:
                # Prevent 100% CPU core usage when idle (prevents thermal throttling)
                time.sleep(0.005)

    def process(self, current_roi: np.ndarray, bg_crop: np.ndarray) -> np.ndarray:
        """Returns composited frame with live spatial clones."""
        
        # Feed the latest frame to the background thread
        if self._frame_to_process is None:
            self._frame_to_process = current_roi.copy()
            
        # If AI hasn't finished the very first frame yet, return normally
        if self.latest_mask is None:
            return current_roi.copy()
            
        mask = self.latest_mask

        # 2. Fade logic for smooth entry/exit
        if self._exiting:
            self._exit_t = max(0.0, self._exit_t - self._exit_spd)
            if self._exit_t <= 0.0:
                self._exiting = False
                self._active  = False
                return current_roi.copy()
        elif self._exit_t < 1.0:
            self._exit_t = min(1.0, self._exit_t + self._exit_spd)

        # 3. Fast Numpy Shifting for Buttery Smooth Performance
        ox = self.offset_x
        h, w = current_roi.shape[:2]

        # Prepare masks using C-fast slicing instead of slow warpAffine
        left_mask = np.zeros_like(mask)
        left_mask[:, :-ox] = mask[:, ox:]

        right_mask = np.zeros_like(mask)
        right_mask[:, ox:] = mask[:, :-ox]

        # Prevent clones from drawing OVER the real person
        left_mask[mask > 127] = 0
        right_mask[mask > 127] = 0

        # Prevent clones from drawing over each other
        right_mask[left_mask > 127] = 0

        # Prepare shifted images
        shifted_left = np.zeros_like(current_roi)
        shifted_left[:, :-ox] = current_roi[:, ox:]

        shifted_right = np.zeros_like(current_roi)
        shifted_right[:, ox:] = current_roi[:, :-ox]

        # 4. Composite
        if self._exit_t >= 1.0:
            # 100% absolute, use ultra-fast boolean masking
            result = current_roi.copy()
            result = np.where(left_mask[..., None] > 127, shifted_left, result)
            result = np.where(right_mask[..., None] > 127, shifted_right, result)
            return result
        else:
            # Fade out/in using float math only during the 15-frame transition
            result = current_roi.astype(np.float32)
            opacity = self._exit_t

            l_mask_f = (left_mask.astype(np.float32) / 255.0)[..., None] * opacity
            r_mask_f = (right_mask.astype(np.float32) / 255.0)[..., None] * opacity

            result = result * (1.0 - l_mask_f) + shifted_left.astype(np.float32) * l_mask_f
            result = result * (1.0 - r_mask_f) + shifted_right.astype(np.float32) * r_mask_f
            
            return np.clip(result, 0, 255).astype(np.uint8)

    def trigger_exit(self):
        if self._active:
            self._exiting = True
            self._exit_t  = 1.0

    def clear(self):
        self._active  = True
        self._exiting = False
        self._exit_t  = 0.0

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_exiting(self) -> bool:
        return self._exiting

    def close(self):
        """Cleanly shuts down the background thread and releases the AI model."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.segmenter.close()
