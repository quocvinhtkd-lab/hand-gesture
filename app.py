import cv2, time, joblib, subprocess
import numpy as np
import mediapipe as mp
from collections import deque, Counter
from utils import normalize

model = joblib.load("models/svm.pkl")
le = joblib.load("models/label_encoder.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.6)
draw = mp.solutions.drawing_utils

def volume(delta):
    out = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                         capture_output=True, text=True).stdout.strip()
    v = max(0, min(100, int(out or 50) + delta))
    subprocess.run(["osascript", "-e", f"set volume output volume {v}"])

def key(code):
    subprocess.run(["osascript", "-e", f'tell application "System Events" to key code {code}'])

ACTIONS = {
    "thumbs_up": lambda: volume(+10),
    "fist":      lambda: volume(-10),
    "peace":     lambda: key(124),
    "open_palm": lambda: key(123),
}
ACTION_NAMES = {"thumbs_up": "Volume +", "fist": "Volume -",
                "peace": "Next slide", "open_palm": "Prev slide"}

CONF_TH, WINDOW, COOLDOWN = 0.85, 7, 1.2
history = deque(maxlen=WINDOW)
last_action, prev_t = 0, time.time()
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    text, act = "No hand", ""

    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        side = res.multi_handedness[0].classification[0].label
        draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        probs = model.predict_proba(normalize(lm.landmark, side)[None])[0]
        idx, conf = probs.argmax(), probs.max()
        history.append(le.classes_[idx] if conf > CONF_TH else "unknown")
        label, votes = Counter(history).most_common(1)[0]
        if votes >= WINDOW - 2 and label != "unknown":
            text = f"{label} ({conf:.2f})"
            act = ACTION_NAMES.get(label, "")
            if label in ACTIONS and time.time() - last_action > COOLDOWN:
                ACTIONS[label](); last_action = time.time()
        else:
            text = "..."
    else:
        history.clear()

    fps = 1 / max(time.time() - prev_t, 1e-6); prev_t = time.time()
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Action: {act}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release(); cv2.destroyAllWindows()
