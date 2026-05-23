"""
train.py — Train ASL classifier using scikit-learn MLPClassifier
No TensorFlow needed — works with any numpy version.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import json

DATA_CSV     = "data/landmarks.csv"
MODEL_PATH   = "model/asl_model.pkl"
ENCODER_PATH = "model/label_encoder.pkl"
SCALER_PATH  = "model/scaler.pkl"
CLASSES_PATH = "model/classes.json"
RANDOM_SEED  = 42


def normalize_landmarks(X):
    X = X.reshape(-1, 21, 3)
    X = X - X[:, 0:1, :]
    norms = np.linalg.norm(X, axis=2, keepdims=True)
    max_norm = norms.max(axis=1, keepdims=True) + 1e-8
    X = X / max_norm
    return X.reshape(-1, 63)


def plot_confusion(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes,
                yticklabels=classes, cmap="Blues", linewidths=0.5)
    plt.title("Confusion Matrix — ASL Classifier")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("model/confusion_matrix.png", dpi=150)
    print("[INFO] Saved model/confusion_matrix.png")


def main():
    print("[INFO] Loading data...")
    df = pd.read_csv(DATA_CSV)
    X = df.drop("label", axis=1).values.astype(np.float32)
    y_raw = df["label"].values
    print(f"[INFO] {len(X)} samples, {len(set(y_raw))} classes: {sorted(set(y_raw))}")

    X = normalize_landmarks(X)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = list(le.classes_)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    print("[INFO] Training MLP classifier...")
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        max_iter=500,
        random_state=RANDOM_SEED,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=True,
        learning_rate_init=0.001,
        n_iter_no_change=20,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n[RESULT] Validation accuracy: {acc*100:.1f}%")
    print("\n[REPORT]\n", classification_report(y_val, y_pred, target_names=classes))

    os.makedirs("model", exist_ok=True)
    with open(MODEL_PATH,   "wb") as f: pickle.dump(model, f)
    with open(ENCODER_PATH, "wb") as f: pickle.dump(le, f)
    with open(SCALER_PATH,  "wb") as f: pickle.dump(scaler, f)
    with open(CLASSES_PATH, "w")  as f: json.dump(classes, f)

    plot_confusion(y_val, y_pred, classes)
    print(f"\n[DONE] Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()