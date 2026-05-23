"""
app.py — Flask web app with live webcam feed in browser.

Run:  python app.py
Open: http://localhost:5000
"""

import cv2
import mediapipe as mp
import numpy as np
import base64
import json
import time
from collections import deque
from flask import Flask, render_template, Response, request, jsonify

from utils.predictor import SignPredictor

app = Flask(__name__)

# ── Globals (shared across requests) ─────────────────────────────────────────
predictor  = None
cap        = None
mp_hands_  = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles
hands_obj  = None

sentence      = ""
history_buf   = deque(maxlen=10)
last_letter   = None
same_since    = None
AUTO_DELAY    = 2.0


def get_predictor():
    global predictor
    if predictor is None:
        try:
            predictor = SignPredictor()
        except FileNotFoundError as e:
            print(f"[WARN] {e}")
    return predictor


def get_hands():
    global hands_obj
    if hands_obj is None:
        hands_obj = mp_hands_.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
    return hands_obj


def majority_vote(buf):
    if not buf:
        return "?", 0.0
    counts = {}
    for item in buf:
        counts[item] = counts.get(item, 0) + 1
    winner = max(counts, key=counts.get)
    return winner, counts[winner] / len(buf)


def generate_frames():
    global cap, sentence, history_buf, last_letter, same_since

    cap = cv2.VideoCapture(0)
    hands = get_hands()
    pred  = get_predictor()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        current_pred = "?"
        current_conf = 0.0
        auto_progress = 0.0
        top_probs = {}

        if result.multi_hand_landmarks and pred is not None:
            for hl in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands_.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

            lm = np.array([[p.x, p.y, p.z]
                           for p in result.multi_hand_landmarks[0].landmark]).flatten()
            label, conf, all_probs = pred.predict(lm)
            history_buf.append(label)
            smooth_label, smooth_conf = majority_vote(history_buf)
            current_pred = smooth_label
            current_conf = round(smooth_conf * 100, 1)

            top_probs = dict(sorted(all_probs.items(), key=lambda x: -x[1])[:5])
            top_probs = {k: round(v * 100, 1) for k, v in top_probs.items()}

            if smooth_label != "?" and smooth_label == last_letter:
                elapsed = time.time() - same_since
                auto_progress = min(elapsed / AUTO_DELAY, 1.0)
                if elapsed >= AUTO_DELAY:
                    sentence += smooth_label
                    same_since = time.time()
            else:
                last_letter = smooth_label
                same_since  = time.time()
        else:
            history_buf.clear()

        # Encode frame as JPEG → base64 for SSE
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_b64 = base64.b64encode(buffer).decode("utf-8")

        payload = json.dumps({
            "frame":    frame_b64,
            "pred":     current_pred,
            "conf":     current_conf,
            "auto":     round(auto_progress, 3),
            "sentence": sentence,
            "top_probs": top_probs,
        })
        yield f"data: {payload}\n\n"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/stream")
def stream():
    return Response(generate_frames(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/action", methods=["POST"])
def action():
    global sentence
    data = request.json
    act  = data.get("action")
    if act == "add" and data.get("letter", "?") != "?":
        sentence += data["letter"]
    elif act == "delete":
        sentence = sentence[:-1]
    elif act == "clear":
        sentence = ""
    elif act == "space":
        sentence += " "
    return jsonify({"sentence": sentence})


if __name__ == "__main__":
    get_predictor()
    print("\n[INFO] Open http://localhost:5000 in your browser\n")
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000)
