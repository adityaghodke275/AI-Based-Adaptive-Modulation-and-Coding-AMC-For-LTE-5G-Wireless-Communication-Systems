"""
train_ann_model.py
------------------
Trains a Multi-Layer Perceptron (ANN) on the SNR-MCS dataset.
Saves the trained model as amc_model.pkl for MATLAB integration.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay,
)

# ─── Configuration ───────────────────────────────────────────────────────────
DATASET_PATH  = os.path.join("..", "2_Dataset", "snr_mcs_dataset.csv")
MODEL_PATH    = "amc_model.pkl"
SCALER_PATH   = "scaler.pkl"
RANDOM_STATE  = 42
TEST_SIZE     = 0.2

# ANN Architecture
HIDDEN_LAYERS = (64, 32, 16)   # 3 hidden layers
MAX_ITER      = 500
LEARNING_RATE = 0.001

MCS_NAMES = {0: "QPSK", 1: "16-QAM", 2: "64-QAM", 3: "256-QAM"}


def load_data(path: str):
    df = pd.read_csv(path)
    X = df[["snr_db"]].values          # Feature: noisy SNR
    y = df["mcs_index"].values         # Target: MCS class
    return X, y


def build_model():
    return MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=1e-4,               # L2 regularization
        learning_rate_init=LEARNING_RATE,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        verbose=False,
    )


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    labels = [MCS_NAMES[i] for i in range(4)]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("ANN MCS Prediction – Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"   Confusion matrix saved → {save_path}")
    plt.close()


def plot_loss_curve(model, save_path=None):
    if not hasattr(model, "loss_curve_"):
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(model.loss_curve_, label="Training Loss", color="#1C7293")
    if hasattr(model, "validation_scores_"):
        ax.plot(model.validation_scores_, label="Validation Accuracy",
                color="#F96167", linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss / Accuracy", fontsize=12)
    ax.set_title("ANN Training Curve", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"   Training curve saved → {save_path}")
    plt.close()


def main():
    print("=" * 55)
    print("  AI-AMC: ANN Model Training")
    print("=" * 55)

    # ── Load data ────────────────────────────────────────
    print("\n[1/5] Loading dataset...")
    X, y = load_data(DATASET_PATH)
    print(f"      Samples: {len(X)}  |  Features: {X.shape[1]}")

    # ── Split ─────────────────────────────────────────────
    print("[2/5] Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Scale ─────────────────────────────────────────────
    print("[3/5] Scaling features (StandardScaler)...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Train ─────────────────────────────────────────────
    print("[4/5] Training ANN model...")
    print(f"      Architecture : Input(1) → {HIDDEN_LAYERS} → Output(4)")
    model = build_model()
    model.fit(X_train_s, y_train)
    print(f"      Iterations   : {model.n_iter_}")

    # ── Evaluate ──────────────────────────────────────────
    print("[5/5] Evaluating model...")
    y_pred = model.predict(X_test_s)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n      Test Accuracy : {acc * 100:.2f}%")
    print()
    print(classification_report(
        y_test, y_pred,
        target_names=[MCS_NAMES[i] for i in range(4)]
    ))

    # ── Save model & scaler ───────────────────────────────
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"✅ Model  saved → {MODEL_PATH}")
    print(f"✅ Scaler saved → {SCALER_PATH}")

    # ── Plots ─────────────────────────────────────────────
    plot_confusion_matrix(y_test, y_pred, save_path="confusion_matrix.png")
    plot_loss_curve(model, save_path="training_curve.png")

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
