from ultralytics import YOLO
from gpiozero import OutputDevice
import time
import firebase_admin
from firebase_admin import credentials, db
import cv2

# ---------------- RELAY SETUP ----------------
RELAY_PIN = 17
relay = OutputDevice(RELAY_PIN, active_high=False, initial_value=True)
relay.off()

# ---------------- FIREBASE SETUP ----------------
SERVICE_ACCOUNT_PATH = "/home/pc/Desktop/blaze-fyp-firebase-adminsdk-fbsvc-4b4f2c9cd7.json"
FIREBASE_DB_URL = "https://blaze-fyp-default-rtdb.firebaseio.com/"

cred = credentials.Certificate(SERVICE_ACCOUNT_PATH)
firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
ref = db.reference("BlazeShieldTest")

# ---------------- FIRE DETECTION MODEL ----------------
model = YOLO("/home/pc/Desktop/bestf.pt")  # replace with your model path
print("🔥 System Ready | Camera Live | Waiting for Fire...")

cap = cv2.VideoCapture(0)

# ---------------- THRESHOLDS ----------------
LOW_THRESHOLD = 1000
HIGH_THRESHOLD = 5000
MIN_ON_TIME = 5

sprinkler_on = False
sprinkler_start_time = 0

last_fire_state = False
last_sprinkler_state = False

# ---------------- MAIN LOOP ----------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Camera Error")
            break

        results = model(frame)
        fire_pixels = 0

        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf > 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    area = (x2 - x1) * (y2 - y1)
                    fire_pixels += area
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)  # draw fire box

        # ---------------- DETERMINE FIRE ----------------
        fire_detected = fire_pixels >= LOW_THRESHOLD

        # ---------------- SPRINKLER CONTROL ----------------
        if fire_detected:
            if not sprinkler_on:
                relay.on()
                sprinkler_on = True
                sprinkler_start_time = time.time()
        else:
            if sprinkler_on and (time.time() - sprinkler_start_time > MIN_ON_TIME):
                relay.off()
                sprinkler_on = False

        # ---------------- FIREBASE UPDATE ----------------
        if fire_detected != last_fire_state or sprinkler_on != last_sprinkler_state:
            ref.update({
                "fire_detected": fire_detected,
                "sprinkler": sprinkler_on,
                "intensity": fire_pixels if fire_detected else 0,
                "location": "Lab 1",
                "timestamp": time.time()
            })
            print(f"✅ Firebase Updated | Fire: {fire_detected} | Sprinkler: {sprinkler_on}")
            last_fire_state = fire_detected
            last_sprinkler_state = sprinkler_on

        # ---------------- SHOW LIVE CAMERA ----------------
        cv2.imshow("Blaze Shield – Live Fire Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    relay.off()
    cap.release()
    cv2.destroyAllWindows()
    print("🔥 System Stopped Safely")
