import cv2, csv, os, sys
import mediapipe as mp
from utils import GESTURES, normalize

person = sys.argv[1] if len(sys.argv) > 1 else "p1"
os.makedirs("data", exist_ok=True)
path = "data/gestures.csv"
new_file = not os.path.exists(path)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

label, recording = 0, False
count = {g: 0 for g in GESTURES}
f = open(path, "a", newline="")
writer = csv.writer(f)
if new_file:
    writer.writerow(["person", "label"] + [f"f{i}" for i in range(63)])

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        side = res.multi_handedness[0].classification[0].label
        draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        if recording:
            writer.writerow([person, GESTURES[label]] + list(normalize(lm.landmark, side)))
            count[GESTURES[label]] += 1

    cv2.putText(frame, f"[{label}] {GESTURES[label]} | REC={recording} | n={count[GESTURES[label]]}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("collect", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == 27: break
    elif k == ord(" "): recording = not recording
    elif ord("0") <= k <= ord("9") and (k - ord("0")) < len(GESTURES):
        label = k - ord("0"); recording = False

f.close(); cap.release(); cv2.destroyAllWindows()
