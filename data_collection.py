"""
data_collection.py — Collect your own ASL landmark data via webcam.

HOW TO USE:
  python data_collection.py --label A --samples 200
  python data_collection.py --label B --samples 200
  ... repeat for all letters/words you want

Each run appends rows to data/landmarks.csv.
Each row: 63 landmark values (x,y,z × 21) + label column.

Press SPACE to capture a sample, Q to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
import argparse
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

LANDMARK_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
CSV_PATH = "data/landmarks.csv"


def extract_landmarks(result):
    """Return flat array of 63 values from first detected hand."""
    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        return np.array([[p.x, p.y, p.z] for p in lm]).flatten()
    return None


def collect(label: str, n_samples: int):
    os.makedirs("data", exist_ok=True)

    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    collected = []
    print(f"\n[INFO] Collecting {n_samples} samples for label '{label}'")
    print("  → Press SPACE to capture | Q to quit\n")

    last_auto = time.time()
    AUTO_INTERVAL = 0.3   # auto-capture every 300ms once hand detected

    while len(collected) < n_samples:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # Draw landmarks
        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            # Auto-capture
            now = time.time()
            if now - last_auto > AUTO_INTERVAL:
                lm = extract_landmarks(result)
                if lm is not None:
                    collected.append(lm)
                    last_auto = now

        # HUD
        count = len(collected)
        bar_w = int((count / n_samples) * 300)
        cv2.rectangle(frame, (20, 430), (320, 450), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 430), (20 + bar_w, 450), (0, 220, 100), -1)
        cv2.putText(frame, f"Label: {label}  [{count}/{n_samples}]",
                    (20, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Data Collection — Sign Language", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):   # manual capture
            lm = extract_landmarks(result)
            if lm is not None:
                collected.append(lm)
                print(f"  Captured {len(collected)}/{n_samples}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    if collected:
        df_new = pd.DataFrame(collected, columns=LANDMARK_COLS)
        df_new["label"] = label

        if os.path.exists(CSV_PATH):
            df_old = pd.read_csv(CSV_PATH)
            df_all = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_all = df_new

        df_all.to_csv(CSV_PATH, index=False)
        print(f"\n[SAVED] {len(collected)} samples for '{label}' → {CSV_PATH}")
        print(f"[TOTAL] Dataset now has {len(df_all)} samples")
    else:
        print("[WARN] No samples collected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",   required=True, help="Letter or word (e.g. A, B, hello)")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to collect")
    args = parser.parse_args()
    collect(args.label, args.samples)
