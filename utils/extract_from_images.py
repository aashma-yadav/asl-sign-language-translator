"""
utils/extract_from_images.py
Extract MediaPipe landmarks from the Kaggle ASL Alphabet image dataset.
Saves landmarks to data/landmarks.csv (same format as data_collection.py).

Usage:
    python utils/extract_from_images.py --dataset_path /path/to/asl_alphabet_train

Dataset: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
import argparse
from tqdm import tqdm

mp_hands = mp.solutions.hands
LANDMARK_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
CSV_PATH = "data/landmarks.csv"


def extract_from_image(img_path, hands_obj):
    img = cv2.imread(img_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands_obj.process(rgb)
    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        return np.array([[p.x, p.y, p.z] for p in lm]).flatten()
    return None


def main(dataset_path: str, max_per_class: int = 1000):
    os.makedirs("data", exist_ok=True)

    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    )

    rows = []
    classes = sorted(os.listdir(dataset_path))
    print(f"[INFO] Found {len(classes)} classes: {classes}")

    for cls in classes:
        cls_dir = os.path.join(dataset_path, cls)
        if not os.path.isdir(cls_dir):
            continue
        images = [f for f in os.listdir(cls_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))][:max_per_class]
        success = 0
        for img_file in tqdm(images, desc=f"{cls}", ncols=60):
            lm = extract_from_image(os.path.join(cls_dir, img_file), hands)
            if lm is not None:
                rows.append(np.append(lm, cls))
                success += 1
        print(f"  {cls}: {success}/{len(images)} landmarks extracted")

    hands.close()

    if rows:
        cols = LANDMARK_COLS + ["label"]
        df = pd.DataFrame(rows, columns=cols)
        df.to_csv(CSV_PATH, index=False)
        print(f"\n[SAVED] {len(df)} samples → {CSV_PATH}")
        print(f"Class distribution:\n{df['label'].value_counts()}")
    else:
        print("[ERROR] No landmarks extracted. Check dataset path.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", required=True, help="Path to asl_alphabet_train folder")
    parser.add_argument("--max_per_class", type=int, default=1000)
    args = parser.parse_args()
    main(args.dataset_path, args.max_per_class)
