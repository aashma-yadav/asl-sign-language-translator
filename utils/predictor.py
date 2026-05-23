"""
utils/predictor.py — Loads sklearn model and provides predict() helper.
"""

import numpy as np
import pickle
import json
import os


class SignPredictor:
    def __init__(
        self,
        model_path="model/asl_model.pkl",
        encoder_path="model/label_encoder.pkl",
        scaler_path="model/scaler.pkl",
        classes_path="model/classes.json",
        confidence_threshold=0.70,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'.\n"
                "Run: python model/train.py"
            )

        with open(model_path,   "rb") as f: self.model   = pickle.load(f)
        with open(encoder_path, "rb") as f: self.encoder = pickle.load(f)
        with open(scaler_path,  "rb") as f: self.scaler  = pickle.load(f)
        with open(classes_path)       as f: self.classes = json.load(f)

        self.threshold = confidence_threshold
        print(f"[Predictor] Loaded model. Classes: {self.classes}")

    @staticmethod
    def normalize(landmarks_flat):
        X = landmarks_flat.reshape(21, 3)
        X = X - X[0]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        max_norm = norms.max() + 1e-8
        X = X / max_norm
        return X.flatten().astype(np.float32)

    def predict(self, landmarks_flat):
        x = self.normalize(landmarks_flat).reshape(1, -1)
        x = self.scaler.transform(x)
        probs = self.model.predict_proba(x)[0]
        idx   = int(np.argmax(probs))
        conf  = float(probs[idx])
        label = self.classes[idx] if conf >= self.threshold else "?"
        prob_dict = {cls: float(p) for cls, p in zip(self.classes, probs)}
        return label, conf, prob_dict