"""
realtime.py — Standalone real-time ASL translator (OpenCV window).

Usage:
    python realtime.py

Controls:
    SPACE  — add current letter to sentence
    BACK   — delete last letter
    ENTER  — speak the sentence (pyttsx3 TTS) and clear
    C      — clear sentence
    Q      — quit
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import pyttsx3
import threading
from collections import deque
from utils.predictor import SignPredictor

# ── Config ────────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW     = 10   # majority vote over last N frames
AUTO_ADD_DELAY       = 2.0  # seconds of same letter before auto-add to sentence
FONT                 = cv2.FONT_HERSHEY_SIMPLEX

mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles


def speak_async(text: str):
    """Run TTS in a background thread so it doesn't block video."""
    def _run():
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_run, daemon=True).start()


def draw_hud(frame, sentence, prediction, confidence, history_buf, auto_progress):
    h, w = frame.shape[:2]

    # ── Top bar (sentence) ──────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 60), (15, 15, 15), -1)
    display = sentence if sentence else "[ Start signing... ]"
    cv2.putText(frame, display, (16, 42), FONT, 1.0, (240, 240, 240), 1)

    # ── Bottom panel ────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, h - 110), (w, h), (15, 15, 15), -1)

    # Letter prediction
    color = (80, 220, 120) if confidence >= CONFIDENCE_THRESHOLD else (80, 80, 80)
    cv2.putText(frame, prediction, (24, h - 60), FONT, 3.0, color, 3)

    # Confidence bar
    bar_x, bar_y = 130, h - 90
    bar_w = 300
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), (60, 60, 60), -1)
    fill = int(bar_w * confidence)
    bar_color = (80, 220, 120) if confidence >= CONFIDENCE_THRESHOLD else (80, 140, 220)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 18), bar_color, -1)
    cv2.putText(frame, f"{confidence*100:.0f}%", (bar_x + bar_w + 10, bar_y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Auto-add timer ring
    if auto_progress > 0:
        cx, cy, r = w - 50, h - 55, 30
        angle = int(360 * auto_progress)
        cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, angle, (80, 220, 120), 4)
        cv2.putText(frame, "AUTO", (cx - 18, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # Controls hint
    hints = "SPACE=add  BACK=del  ENTER=speak  C=clear  Q=quit"
    cv2.putText(frame, hints, (16, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)

    # Smoothing buffer visualisation (small pills)
    for i, ch in enumerate(list(history_buf)[-15:]):
        x = 130 + i * 22
        cv2.rectangle(frame, (x, h - 38), (x + 18, h - 22), (40, 40, 40), -1)
        cv2.putText(frame, ch, (x + 3, h - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    return frame


def majority_vote(buf):
    if not buf:
        return "?", 0.0
    counts = {}
    for item in buf:
        counts[item] = counts.get(item, 0) + 1
    winner = max(counts, key=counts.get)
    conf = counts[winner] / len(buf)
    return winner, conf


def main():
    predictor = SignPredictor(confidence_threshold=CONFIDENCE_THRESHOLD)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        model_complexity=1,
    )

    sentence     = ""
    history_buf  = deque(maxlen=SMOOTHING_WINDOW)
    same_since   = None   # timestamp when current letter streak started
    last_letter  = None
    current_pred = "?"
    current_conf = 0.0

    print("[INFO] Real-time ASL Translator running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb.copy())

        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

            lm = np.array([[p.x, p.y, p.z]
                           for p in result.multi_hand_landmarks[0].landmark]).flatten()
            label, conf, _ = predictor.predict(lm)
            history_buf.append(label)
            smooth_label, smooth_conf = majority_vote(history_buf)
            current_pred = smooth_label
            current_conf = smooth_conf if conf >= CONFIDENCE_THRESHOLD else conf

            # Auto-add logic
            if smooth_label != "?" and smooth_label == last_letter:
                elapsed = time.time() - same_since
                auto_progress = min(elapsed / AUTO_ADD_DELAY, 1.0)
                if elapsed >= AUTO_ADD_DELAY:
                    sentence += smooth_label
                    same_since = time.time()
            else:
                last_letter  = smooth_label
                same_since   = time.time()
                auto_progress = 0.0
        else:
            current_pred = "?"
            current_conf = 0.0
            auto_progress = 0.0
            history_buf.clear()

        frame = draw_hud(frame, sentence, current_pred, current_conf,
                         history_buf, auto_progress)

        cv2.imshow("ASL Sign Language Translator", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("a") and current_pred != "?":
            sentence += current_pred          # A key = add letter
        elif key in (32,):                    # SPACE = space between words  
            sentence += " "
        elif key in (8, 127):                 # BACKSPACE/DELETE
            sentence = sentence[:-1]
        elif key == 13:                       # ENTER = speak
            if sentence.strip():
                speak_async(sentence)
                sentence = ""
        elif key == ord("c"):
            sentence = ""

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
