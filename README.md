# RealityFrame 🔲✨

A computer vision side project exploring gesture-controlled, real-time visual effects and augmented reality portals.

RealityFrame allows you to seamlessly apply real-time filters, clone yourself, and spawn interactive portals using nothing but your webcam and hand gestures. It relies on **MediaPipe** for high-performance skeletal hand tracking and **OpenCV** for rendering dynamic visual effects.

---

## 🛠️ Tech Stack & Requirements

*   **Python 3.11+**
*   **OpenCV** (`opencv-python>=4.8.0`): Video capture, matrix operations, HUD rendering, and core visual effects.
*   **MediaPipe** (`mediapipe>=0.10.0`): Machine learning backend for robust real-time hand landmark tracking and background segmentation.
*   **NumPy** (`numpy>=1.24.0`): High-performance array operations for masks, alpha blending, and image arithmetic.

---

## 🚀 Workflow & How It Works

When you launch RealityFrame, it operates through a distinct lifecycle and state machine:

1.  **Background Calibration**: 
    When the app first starts, you will see a prompt to **"Step OUT of frame"**. The application uses the first few frames to build a static model of your room (`BackgroundModel`). This clean background plate is strictly required for advanced effects like Ghosting and Cloning.
2.  **Hand Tracking & Skeletal Mapping**: 
    Once calibrated, you can step back in. MediaPipe begins tracking your hands (21 3D landmarks per hand).
3.  **The Portal State Machine**:
    By default, effects are applied to the whole screen. However, if you form a specific gesture, you can spawn a "Portal". Visual effects are then strictly confined to the bounds of the portal you are holding.

---

## ✋ Gestures & Controls

RealityFrame is designed to be entirely hands-free once launched. 

### Core Gestures
*   **📸 The L-Frame (Spawn Portal):**
    *   *How:* Use both hands to form a photographer's frame (extend thumbs and index fingers at right angles, creating a box).
    *   *Action:* Spawns a glowing AR portal between your fingers. Whatever effect is active will now *only* render inside this bounding box! If you drop the gesture, the portal closes and the effect returns to full screen.
*   **🤏 The Pinch (Cycle Effects):**
    *   *How:* Bring your thumb and index finger together (a standard pinch). The engine uses depth-invariant calculations based on your hand size to ensure it detects deliberate pinches accurately.
    *   *Action:* Instantly cycles to the next visual effect in the manager. 
*   **✊ The Fist (Toggle Clone Mode):**
    *   *How:* Close all your fingers tightly into a fist and hold it for a fraction of a second (8 frames).
    *   *Action:* Activates **Clone Mode**. This uses the deep-learning selfie segmentation model to cut you out of the background and duplicate/clone your body across the screen. Hold a fist again to exit.

### Keyboard Fallbacks
*   `q` : Quit application
*   `r` : Start/Stop recording a video (saves to `.mp4` or `.avi`)
*   `1-5`: Manually switch effects (Normal, Vintage, Ghost, Thermal, Sketch)

---

## 🎨 Visual Effects Engine

The system is built on a modular `BaseEffect` architecture allowing dynamic swapping of pipelines.

*   **Normal**: Raw camera feed pass-through.
*   **Vintage**: Applies sepia tones, noise grain, and a soft vignette.
*   **Ghost**: Uses the clean background model to render you semi-transparent, leaving a trailing translucent echo as you move.
*   **Thermal**: Simulates an infrared FLIR camera using a mapped heatmap color palette.
*   **Sketch**: Runs edge detection and inverse thresholding to turn the video feed into a live pencil drawing.
*   **Clone (TFLite Backend)**: Loads `models/selfie_multiclass_256x256.tflite` to perform pixel-perfect semantic segmentation, separating the human from the background, and then composites a clone on the screen.

---

## 📂 Project Structure

```text
RealityFrame/
├── core/
│   ├── bg_model.py       # Captures and stores the clean background plate
│   ├── camera.py         # Hardware video stream management
│   ├── config.py         # Resolution and threshold settings
│   └── state.py          # State machine (Normal vs Portal_Active)
├── effects/
│   ├── base_effect.py    # Abstract interface for all filters
│   ├── clone.py          # MediaPipe segmentation & cloning logic
│   ├── effect_manager.py # Handles routing and Pinch-to-cycle logic
│   └── (ghost, sketch, thermal, vintage).py # Effect implementations
├── graphics/
│   └── renderer.py       # Draws the HUD, text overlays, and portal borders
├── models/
│   └── selfie_multiclass_256x256.tflite # ML Model required for cloning
├── vision/
│   ├── filter.py         # Exponential Moving Average (EMA) for smooth bounding boxes
│   ├── gesture.py        # Core math for Pinch, Fist, and L-Frame detection
│   ├── snap_detector.py  # Experimental finger-snap velocity detection
│   └── tracker.py        # MediaPipe Hands wrapper
├── main.py               # The main loop hooking everything together
└── requirements.txt      # Dependencies
```

---

## 🔮 Future Improvements

- Add support for detecting rapid finger snaps (`snap_detector.py` is built but not fully hooked into the state machine).
- Introduce customizable UI overlays and particle systems inside the portal.
- Multi-threading the `main.py` pipeline to decouple rendering from the ML inference, unlocking higher framerates.
