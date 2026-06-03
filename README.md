# RealityFrame

A fun computer vision side project exploring gesture-controlled realtime visual effects. 

RealityFrame allows you to apply real-time filters and effects using your webcam and hand gestures. It uses MediaPipe for robust hand tracking and OpenCV for rendering high-performance visual effects.

## Features

- **Real-time Hand Tracking:** Robust detection and tracking of hand landmarks.
- **Gesture Control:** Control effects intuitively using hand gestures (e.g., pinching, snapping, L-shapes).
- **Dynamic Visual Effects:** A collection of visual effects including Sketch, Thermal, Ghost, Vintage, and more.
- **Interactive UI:** Smooth transitions and visual feedback for gestures.
- **Background Segmentation:** (Optional depending on effect) Ability to isolate the foreground from the background.

## Tech Stack

- **Python 3**
- **OpenCV (`cv2`)**: For video capture, image processing, and rendering.
- **MediaPipe**: For real-time hand tracking and gesture recognition.
- **NumPy**: For high-performance matrix and array operations.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/RealityFrame.git
   cd RealityFrame
   ```

2. **Set up a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main application script:

```bash
python main.py
```

Press `q` in the video window to quit the application.

## Controls

* **Gestures**: Use your hands in front of the camera to switch or modify effects dynamically. Check out the specific effect implementations in `effects/` to see supported gestures (e.g., pinching or snapping).
* **Keyboard**:
  * `q`: Quit the application.

## Project Structure

```
RealityFrame/
├── core/             # Application state, configuration, and camera handling
├── effects/          # Visual effect implementations
├── graphics/         # Rendering and animation utilities
├── models/           # Pre-trained models (e.g., tflite files)
├── vision/           # Hand tracking, gesture recognition, and filtering
├── main.py           # Main application entry point
├── requirements.txt  # Python dependencies
└── .gitignore        # Git ignore rules
```

## Future Improvements

- Add more complex multi-hand gestures.
- Improve performance with multi-threading or hardware acceleration.
- Introduce customizable UI overlays.
- Add support for saving custom effect presets.
