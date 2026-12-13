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

# Màu BGR cho từng cử chỉ (dễ phân biệt)
COLORS = {
    "fist":      (60, 76, 231),    # đỏ
    "open_palm": (113, 204, 46),   # xanh lá
    "peace":     (219, 152, 52),   # xanh dương
    "thumbs_up": (15, 196, 241),   # vàng
    "ok":        (182, 89, 155),   # tím
    "point":     (34, 126, 230),   # cam
}
WHITE, DARK, GRAY = (255, 255, 255), (30, 30, 30), (200, 200, 200)
FONT = cv2.FONT_HERSHEY_DUPLEX

def put_text(img, text, org, scale, color, thick=2):
    """Chữ có viền đen để luôn đọc được trên mọi nền."""
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)

def panel(img, x1, y1, x2, y2, alpha=0.55):
    """Hộp nền đen mờ."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), DARK, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def fps_color(f):
    return (113, 204, 46) if f >= 20 else (15, 196, 241) if f >= 12 else (60, 76, 231)

CONF_TH, WINDOW, COOLDOWN = 0.85, 7, 1.2
history = deque(maxlen=WINDOW)
last_action, prev_t, fps_smooth = 0, time.time(), 0.0
flash_until, flash_text = 0, ""
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    label, conf, act, state = None, 0.0, "", "No hand"

    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        side = res.multi_handedness[0].classification[0].label
        draw.draw_landmarks(
            frame, lm, mp_hands.HAND_CONNECTIONS,
            draw.DrawingSpec(color=(0, 255, 255), thickness=4, circle_radius=5),
            draw.DrawingSpec(color=(255, 255, 255), thickness=3))
        probs = model.predict_proba(normalize(lm.landmark, side)[None])[0]
        idx, conf = probs.argmax(), probs.max()
        history.append(le.classes_[idx] if conf > CONF_TH else "unknown")
        top, votes = Counter(history).most_common(1)[0]
        if votes >= WINDOW - 2 and top != "unknown":
            label, state = top, "OK"
            act = ACTION_NAMES.get(label, "")
            if label in ACTIONS and time.time() - last_action > COOLDOWN:
                ACTIONS[label](); last_action = time.time()
                flash_until, flash_text = time.time() + 0.8, act
        else:
            state = "Detecting..."
    else:
        history.clear()

    now = time.time()
    fps_smooth = 0.9 * fps_smooth + 0.1 * (1 / max(now - prev_t, 1e-6)); prev_t = now

    # ===== Bảng thông tin phía trên =====
    panel(frame, 0, 0, w, 150)
    if label:
        c = COLORS.get(label, WHITE)
        cv2.rectangle(frame, (0, 0), (14, 150), c, -1)                       # vạch màu bên trái
        put_text(frame, label.upper().replace("_", " "), (30, 62), 1.9, c, 3)
        put_text(frame, f"Confidence: {conf*100:.0f}%", (30, 105), 0.95, WHITE, 2)
        # Thanh confidence
        cv2.rectangle(frame, (30, 120), (330, 138), (70, 70, 70), -1)
        cv2.rectangle(frame, (30, 120), (30 + int(300 * conf), 138), c, -1)
    else:
        put_text(frame, state, (30, 70), 1.6, GRAY, 3)
        put_text(frame, "Show your hand to the camera", (30, 112), 0.9, WHITE, 2)

    # FPS (góc phải, đổi màu theo tốc độ)
    put_text(frame, f"FPS {fps_smooth:.0f}", (w - 230, 62), 1.5, fps_color(fps_smooth), 3)

    # Action (góc phải, dưới FPS)
    if act:
        put_text(frame, f"Action: {act}", (w - 430, 112), 1.0, (0, 215, 255), 2)

    # ===== Thông báo lớn khi vừa thực hiện hành động =====
    if now < flash_until:
        panel(frame, w // 2 - 260, h - 130, w // 2 + 260, h - 50, 0.7)
        put_text(frame, flash_text, (w // 2 - 230, h - 72), 1.6, (0, 255, 200), 3)

    # ===== Chú thích phím =====
    put_text(frame, "ESC: thoat", (w - 190, h - 20), 0.7, GRAY, 1)

    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release(); cv2.destroyAllWindows()
