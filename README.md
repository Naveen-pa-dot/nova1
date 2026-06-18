# Blind Assistant

A simple desktop UI for webcam object detection and voice alerts.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Install dependencies with the correct Gemini client package:
   ```bash
   pip install -r requirements.txt
   ```
3. The app is already configured to use your provided Gemini API key.
4. Run the app:
   ```bash
   python app.py
   ```

## Features
- Start/Stop camera controls
- Voice alert toggle
- Live detected objects panel
- Optional Gemini-based scene description
- Camera preview for visualization

## Notes
- Press `q` in the camera window to stop the session.
- For a phone camera, replace the webcam source in the code with your IP webcam URL.
- If `GEMINI_API_KEY` is not set, the app will still work using YOLO voice output only.
