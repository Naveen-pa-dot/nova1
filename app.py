import os
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import pyttsx3
from PIL import Image, ImageTk
from ultralytics import YOLO

try:
    from google import genai as google_genai
except ImportError:
    google_genai = None


# Make speech engine global and reusable
engine = pyttsx3.init()
engine.setProperty("rate", 170)

speech_lock = threading.Lock()


def speak_audio(text):
    """Thread-safe voice output for blind users."""
    try:
        with speech_lock:
            engine.say(text)
            engine.runAndWait()
    except Exception as e:
        print(f"Audio Output Error: {e}")


def describe_with_gemini(frame, object_names):
    """Use Gemini only if the API key is available; otherwise return None."""
    if not gemini_enabled or gemini_client is None or frame is None:
        return None

    global last_gemini_request_time
    current_time = time.time()
    if current_time - last_gemini_request_time < gemini_cooldown:
        return None

    last_gemini_request_time = current_time

    try:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None

        prompt = (
            "You are helping a blind person. Describe only what is in front of the camera in simple words. "
            f"Detected objects are: {', '.join(object_names)}. "
            "Mention the main object, its approximate distance, and say whether it is close, medium, or far. "
            "Keep the response short and clear."
        )
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[prompt, {"mime_type": "image/jpeg", "data": encoded.tobytes()}],
        )
        text = response.text.strip() if hasattr(response, "text") else ""
        return text if text else None
    except Exception as e:
        print(f"Gemini description error: {e}")
        return None


# ==========================================
# 1. MODEL LOAD
# ==========================================
print("AI Model load ho raha hai... thoda intezar karein.")
model = YOLO("yolov8n.pt")
print("AI Model taiyar hai!")

# ==========================================
# 3. GEMINI API SETUP (OPTIONAL)
# ==========================================
GEMINI_API_KEY = "AIzaSyCEVRshEHyG6skTSUO272WUtHNQbtSzb8Q"
if google_genai is not None and GEMINI_API_KEY:
    try:
        gemini_client = google_genai.Client(api_key=GEMINI_API_KEY)
        gemini_enabled = True
    except Exception as e:
        print(f"Gemini client init error: {e}")
        gemini_client = None
        gemini_enabled = False
else:
    gemini_client = None
    gemini_enabled = False

# ==========================================
# 4. CAMERA SETUP
# ==========================================
def initialize_camera():
    """Try multiple camera backends/indexes for Windows compatibility."""
    for index in range(3):
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                for _ in range(5):
                    ok, frame = capture.read()
                    if ok and frame is not None and frame.size > 0:
                        return capture
                capture.release()

    # Fallback to default behavior
    fallback = cv2.VideoCapture(0)
    if fallback.isOpened():
        return fallback
    return None


cap = initialize_camera()

# Global state
last_spoken_time = {}
cooldown_period = 3
running = False
voice_enabled = True
last_detected = []
last_summary_time = 0
last_voice_sentence = ""
last_gemini_request_time = 0
gemini_cooldown = 8


class BlindAssistantUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Blind Assistant")
        self.root.geometry("760x460")
        self.root.configure(bg="#eef3ff")
        self.root.resizable(False, False)

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("TButton", padding=8)
        self.style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"))
        self.style.configure("Status.TLabel", font=("Segoe UI", 11))

        self.build_ui()
        self.thread = None

    def build_ui(self):
        header = ttk.Label(
            self.root,
            text="Blind Assistant",
            style="Header.TLabel",
            foreground="#1f3a8a",
        )
        header.pack(pady=(16, 8))

        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill="x", padx=20, pady=6)

        self.start_btn = ttk.Button(top_frame, text="Start Camera", command=self.start_detection)
        self.start_btn.pack(side="left", padx=(0, 10))

        self.stop_btn = ttk.Button(top_frame, text="Stop", command=self.stop_detection)
        self.stop_btn.pack(side="left")
        self.stop_btn.state(["disabled"])

        self.voice_var = tk.BooleanVar(value=True)
        voice_check = ttk.Checkbutton(
            top_frame,
            text="Voice Alerts",
            variable=self.voice_var,
            command=self.toggle_voice,
        )
        voice_check.pack(side="left", padx=(18, 0))

        status_card = ttk.Frame(self.root, padding=12)
        status_card.pack(fill="x", padx=20, pady=10)

        ttk.Label(status_card, text="Status:", style="Status.TLabel").pack(anchor="w")
        self.status_label = ttk.Label(
            status_card,
            text="Ready to start",
            foreground="#2563eb",
            style="Status.TLabel",
        )
        self.status_label.pack(anchor="w", pady=(4, 0))

        video_card = ttk.Frame(self.root, padding=12)
        video_card.pack(fill="both", padx=20, pady=6)

        self.video_label = ttk.Label(video_card)
        self.video_label.pack()

        info_card = ttk.Frame(self.root, padding=12)
        info_card.pack(fill="x", padx=20, pady=6)

        ttk.Label(info_card, text="Detected Objects:", style="Status.TLabel").pack(anchor="w")
        self.objects_text = tk.Text(
            info_card,
            height=6,
            width=80,
            bg="#f9fafb",
            fg="#111827",
            relief="solid",
            bd=1,
            font=("Segoe UI", 10),
        )
        self.objects_text.pack(fill="both", pady=(6, 0))
        self.objects_text.config(state="disabled")

        bottom_frame = ttk.Frame(self.root, padding=10)
        bottom_frame.pack(fill="x", padx=20, pady=8)
        ttk.Label(
            bottom_frame,
            text="Tip: Press 'q' in the camera window to stop the feed.",
            foreground="#6b7280",
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def toggle_voice(self):
        global voice_enabled
        voice_enabled = self.voice_var.get()
        self.update_status("Voice alerts enabled" if voice_enabled else "Voice alerts disabled")

    def update_status(self, text):
        self.root.after(0, lambda: self.status_label.config(text=text))

    def update_objects(self, text):
        self.root.after(
            0,
            lambda: self._set_objects_text(text),
        )

    def _set_objects_text(self, text):
        self.objects_text.config(state="normal")
        self.objects_text.delete("1.0", tk.END)
        self.objects_text.insert(tk.END, text)
        self.objects_text.config(state="disabled")

    def show_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        image = image.resize((640, 360), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image=image)
        self.video_label.config(image=photo)
        self.video_label.image = photo

    def start_detection(self):
        global running
        if running:
            return

        if cap is None or not cap.isOpened():
            messagebox.showerror(
                "Camera Error",
                "Camera can't be opened. Please connect a webcam or try another camera source.",
            )
            return

        running = True
        self.root.after(0, lambda: self.start_btn.state(["disabled"]))
        self.root.after(0, lambda: self.stop_btn.state(["!disabled"]))
        self.update_status("Camera starting...")
        self.thread = threading.Thread(target=self.run_detection_loop, daemon=True)
        self.thread.start()

    def stop_detection(self):
        global running
        running = False
        self.root.after(0, lambda: self.start_btn.state(["!disabled"]))
        self.root.after(0, lambda: self.stop_btn.state(["disabled"]))
        self.update_status("Stopping...")

    def run_detection_loop(self):
        global running, last_detected, last_summary_time, last_voice_sentence

        while running:
            success, frame = cap.read()
            if not success or frame is None or frame.size == 0:
                self.update_status("Camera feed unavailable. Check webcam connection.")
                break

            results = model(frame, stream=True, verbose=False)
            current_time = time.time()
            objects_to_speak = []
            detected_items = []

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls = int(box.cls)
                    object_name = model.names[cls]
                    conf = float(box.conf)

                    if conf > 0.40:
                        detected_items.append(f"{object_name} ({conf:.2f})")

                        xyxy = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = map(int, xyxy)
                        box_area = max(0, x2 - x1) * max(0, y2 - y1)
                        frame_area = frame.shape[0] * frame.shape[1]
                        relative_size = box_area / frame_area if frame_area else 0

                        if relative_size > 0.35:
                            distance_hint = "very close"
                        elif relative_size > 0.15:
                            distance_hint = "close"
                        elif relative_size > 0.05:
                            distance_hint = "moderate distance"
                        else:
                            distance_hint = "far"

                        objects_to_speak.append(f"{object_name} is {distance_hint}")

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{object_name} {conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (36, 255, 12),
                            2,
                        )

            last_detected = detected_items
            display_text = "\n".join(last_detected) if last_detected else "No objects detected yet"
            self.update_objects(display_text)

            # Speak every 3 seconds with a summary of what's in front
            if voice_enabled and objects_to_speak:
                summary = ", ".join(objects_to_speak)
                if summary != last_voice_sentence or (current_time - last_summary_time) >= cooldown_period:
                    self.update_status(f"Speaking: {summary}")

                    gemini_summary = describe_with_gemini(frame, objects_to_speak)
                    if gemini_summary and gemini_enabled:
                        voice_text = gemini_summary
                    else:
                        voice_text = f"In front, {summary}"

                    threading.Thread(
                        target=speak_audio,
                        args=(voice_text,),
                        daemon=True,
                    ).start()
                    last_summary_time = current_time
                    last_voice_sentence = summary
            elif voice_enabled:
                self.update_status("Monitoring...")
            elif objects_to_speak:
                self.update_status(f"Detected: {', '.join(objects_to_speak)}")

            self.show_frame(frame)
            time.sleep(0.03)

        running = False
        self.root.after(0, lambda: self.start_btn.state(["!disabled"]))
        self.root.after(0, lambda: self.stop_btn.state(["disabled"]))
        self.update_status("Ready to start")
        self.update_objects("No objects detected yet")

    def on_close(self):
        global running
        running = False
        if cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    BlindAssistantUI(root)
    root.mainloop()
