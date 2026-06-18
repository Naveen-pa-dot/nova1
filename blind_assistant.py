import threading
import time

import cv2
import pyttsx3
from ultralytics import YOLO

# ==========================================
# 1. AUDIO ENGINE SETUP (Aawaz ke liye)
# ==========================================
engine = pyttsx3.init()
engine.setProperty("rate", 160)

# Thread-safe speech control
speech_lock = threading.Lock()


def speak_audio(text):
    """Background mein aawaz nikalega bina camera ko roke."""
    try:
        with speech_lock:
            engine.say(text)
            engine.runAndWait()
    except Exception as e:
        print(f"Audio Output Error: {e}")


# ==========================================
# 2. AI MODEL SETUP (Object Detection)
# ==========================================
print("AI Model load ho raha hai... Kripya thoda intezar karein.")
model = YOLO("yolov8n.pt")
print("AI Model kam ke liye taiyar hai!")

# ==========================================
# 3. CAMERA CONNECTIVITY
# ==========================================
# AGAR COMPUTER KA WEBCAM CHALANA HAI: '0' rakhein
# AGAR MOBILE KA CAMERA CHALANA HAI: Niche '0' ki jagah IP Webcam ka link dalein
# Example: cap = cv2.VideoCapture("http://192.168.1.2:8080/video")
cap = cv2.VideoCapture(0)

# ==========================================
# 4. TRACKING VARIABLES (Duhraane se bachne ke liye)
# ==========================================
last_spoken_time = {}  # Har object ka aakhiri baar bolne ka time track karein
cooldown_period = 3    # Ek hi object ka naam har 3 second baad hi dobara bolega


def main():
    if not cap.isOpened():
        print("Camera open nahi ho rahi hai. Camera check karein.")
        return

    print("\n--- SYSTEM STARTED ---")
    print("Band karne ke liye camera window par 'q' dabayein.\n")

    while True:
        success, frame = cap.read()
        if not success:
            print("Camera feed nahi mil rahi hai.")
            break

        # AI Model se objects detect karein
        results = model(frame, stream=True)
        current_time = time.time()
        objects_to_speak = []

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls)
                object_name = model.names[cls]
                conf = float(box.conf)

                if conf > 0.40:
                    # Agar yeh object naya hai ya cooldown khatam ho chuka hai
                    if (
                        object_name not in last_spoken_time
                        or (current_time - last_spoken_time[object_name] > cooldown_period)
                    ):
                        if object_name not in objects_to_speak:
                            objects_to_speak.append(object_name)
                            last_spoken_time[object_name] = current_time

                    # Screen par box aur naam draw karna
                    x1, y1, x2, y2 = map(int, box.xyxy)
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

        # Voice alert trigger
        if objects_to_speak:
            alert_sentence = ", ".join(objects_to_speak)
            print(f"[ALERT]: {alert_sentence}")
            threading.Thread(
                target=speak_audio,
                args=(alert_sentence,),
                daemon=True,
            ).start()

        # Camera output window dikhayein
        cv2.imshow("Blind Assistant AI System", frame)

        # 'q' key dabane par program band ho jayega
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("System ko band kiya ja raha hai...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
