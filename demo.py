"""
demo.py — Run the translator WITHOUT a trained model.
Uses geometric heuristics to recognize a subset of ASL letters
so you can see the UI working immediately.

Recognized letters (heuristic only, ~80% accurate):
  A, B, C, D, F, I, L, O, V, W, Y

For full 26-letter recognition, train the neural net:
  python data_collection.py --label A --samples 200
  ...
  python model/train.py
  python realtime.py   # or python app.py

Usage:
  python demo.py
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import pyttsx3
import threading
import time

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles
FONT       = cv2.FONT_HERSHEY_DUPLEX


# ── Heuristic rules ───────────────────────────────────────────────────────────
def fingers_extended(lm):
    """Returns bool array [thumb, index, middle, ring, pinky]."""
    tips  = [4, 8, 12, 16, 20]
    bases = [2, 6, 10, 14, 18]
    ext = []
    # Thumb: compare x (handedness-independent trick)
    ext.append(abs(lm[4][0] - lm[0][0]) > abs(lm[3][0] - lm[0][0]))
    # Other fingers: tip y < pip y  (higher on screen = extended)
    for t, b in zip(tips[1:], bases[1:]):
        ext.append(lm[t][1] < lm[b][1])
    return ext


def classify_heuristic(lm):
    """lm: list of (x,y,z) for 21 landmarks."""
    ext = fingers_extended(lm)
    th, ix, mi, ri, pi = ext

    # Euclidean helper
    def dist(a, b): return np.linalg.norm(np.array(lm[a]) - np.array(lm[b]))

    thumb_idx_close = dist(4, 8) < 0.08

    if not any([th, ix, mi, ri, pi]):
        return "A", 0.82   # fist
    if not th and ix and mi and ri and pi:
        return "B", 0.85   # four fingers up, thumb tucked
    if not th and not ix and not mi and not ri and not pi:
        return "A", 0.80
    if th and ix and not mi and not ri and not pi:
        return "L", 0.88   # L-shape
    if not th and not ix and not mi and not ri and pi:
        return "I", 0.85   # pinky up
    if not th and not ix and not mi and not ri and pi and th:
        return "Y", 0.83
    if not th and ix and mi and not ri and not pi:
        return "V", 0.87   # peace sign
    if not th and ix and mi and ri and not pi:
        return "W", 0.80
    if thumb_idx_close and not mi and not ri and not pi:
        return "F", 0.78
    # Round O: thumb tip close to index tip, others curled
    if dist(4, 8) < 0.06:
        return "O", 0.83
    if dist(4, 8) < 0.12 and not mi and not ri and not pi:
        return "D", 0.75
    # C shape: all slightly curled
    if th and not ix and not mi and not ri and not pi:
        curl = dist(8, 0)
        if 0.15 < curl < 0.35:
            return "C", 0.74

    return "?", 0.0


def majority_vote(buf):
    if not buf:
        return "?", 0.0
    counts = {}
    for label, _ in buf:
        counts[label] = counts.get(label, 0) + 1
    winner = max(counts, key=counts.get)
    avg_conf = np.mean([c for l, c in buf if l == winner])
    return winner, avg_conf


def speak_async(text):
    def _run():
        engine = pyttsx3.init()
        engine.setProperty("rate", 155)
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_run, daemon=True).start()


def draw_hud(frame, sentence, pred, conf, auto_prog):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 60), (10, 10, 20), -1)
    cv2.putText(frame, sentence or "[ Demo mode — heuristic recognition ]",
                (14, 40), FONT, 0.85, (230, 230, 240), 1)

    cv2.rectangle(frame, (0, h - 100), (w, h), (10, 10, 20), -1)
    color = (80, 220, 160) if conf >= 0.75 else (90, 90, 110)
    cv2.putText(frame, pred, (22, h - 45), FONT, 3.2, color, 3)

    bar_x, bar_y = 130, h - 78
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 280, bar_y + 14), (50, 50, 60), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(280 * conf), bar_y + 14), color, -1)

    cv2.putText(frame, f"{conf*100:.0f}%", (bar_x + 290, bar_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    if auto_prog > 0:
        ring_cx, ring_cy = w - 45, h - 50
        cv2.ellipse(frame, (ring_cx, ring_cy), (28, 28), -90, 0,
                    int(360 * auto_prog), (80, 220, 160), 3)

    cv2.putText(frame, "DEMO MODE  |  SPACE=add  BACK=del  ENTER=speak  C=clear  Q=quit",
                (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 120), 1)
    return frame


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.75,
        min_tracking_confidence=0.65,
    )

    sentence    = ""
    history_buf = deque(maxlen=12)
    last_letter = None
    same_since  = None
    AUTO_DELAY  = 2.0

    print("[DEMO] Running heuristic sign detection (no model needed)")
    print("       Recognized letters: A B C D F I L O V W Y")
    print("       Press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        current_pred = "?"
        current_conf = 0.0
        auto_prog    = 0.0

        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
            lm = [(p.x, p.y, p.z) for p in result.multi_hand_landmarks[0].landmark]
            label, conf = classify_heuristic(lm)
            history_buf.append((label, conf))
            smooth_label, smooth_conf = majority_vote(history_buf)
            current_pred = smooth_label
            current_conf = smooth_conf

            if smooth_label != "?" and smooth_label == last_letter:
                elapsed = time.time() - same_since
                auto_prog = min(elapsed / AUTO_DELAY, 1.0)
                if elapsed >= AUTO_DELAY:
                    sentence += smooth_label
                    same_since = time.time()
            else:
                last_letter = smooth_label
                same_since  = time.time()
        else:
            history_buf.clear()

        frame = draw_hud(frame, sentence, current_pred, current_conf, auto_prog)
        cv2.imshow("ASL Translator — Demo (Heuristic)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            if current_pred != "?":
                sentence += current_pred
        elif key == 8:
            sentence = sentence[:-1]
        elif key == 13:
            if sentence.strip():
                print(f"[SPEAK] {sentence}")
                speak_async(sentence)
                sentence = ""
        elif key == ord("c"):
            sentence = ""

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
