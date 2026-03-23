"""
Train the threat classifier and RL agent.

Classifier training:
  1. 5-fold stratified cross-validation to measure variance before full training.
  2. Balanced class weights to counteract the Normal-heavy class distribution.
  3. Validation-based early stopping to avoid overfitting.
  4. Full training on the complete training split.
  Training history (per-epoch loss + CV results) saved to models/training_history.json.

RL training:
  D3QN (Double Dueling DQN + PER) on the HoneypotEnv.
  Per-episode diagnostics printed every 50 episodes.

Usage (from honeyiq-defender/):
    python train.py [--data PATH] [--epochs N] [--rl-episodes N]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(__file__))
from app.features import FEATURE_NAMES, ATTACK_CATEGORIES, THREAT_LEVEL, IDX_TO_CATEGORY
from app.classifier import ThreatClassifier
from app.rl_env import HoneypotEnv
from app.rl_agent import DDQNAgent, train_dqn


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def cross_validate(X: np.ndarray, y: np.ndarray, epochs: int, n_folds: int = 5) -> dict:
    """
    Stratified k-fold CV to estimate generalisation variance.
    Returns dict with per-fold and aggregate macro-F1 scores.
    """
    print(f"\n  Running {n_folds}-fold stratified CV (epochs={epochs} per fold)...")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    cv_f1: list = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        fold_clf = ThreatClassifier()
        fold_clf.fit(
            X[tr_idx], y[tr_idx],
            epochs=epochs,
            class_weight="balanced",
            val_data=(X[va_idx], y[va_idx]),
            patience=8,
        )
        preds = fold_clf.predict(X[va_idx])
        f1 = f1_score(y[va_idx], preds, average="macro", zero_division=0)
        cv_f1.append(float(f1))
        print(f"    Fold {fold}/{n_folds}  macro-F1={f1:.4f}")

    mean_f1 = float(np.mean(cv_f1))
    std_f1  = float(np.std(cv_f1))
    print(f"  CV result: macro-F1 = {mean_f1:.4f} ± {std_f1:.4f}")
    return {"fold_f1": cv_f1, "mean_f1": mean_f1, "std_f1": std_f1}


def train_classifier(data_path: str, epochs: int, val_size: float = 0.2) -> tuple:
    print(f"\n{'='*60}")
    print("  Training Threat Classifier")
    print(f"{'='*60}")
    print(f"  Data: {data_path}")

    df = pd.read_csv(data_path)
    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)}   Val: {len(X_val)}")

    # ── Cross-validation ───────────────────────────────────────────────
    cv_epochs = min(epochs, 15)   # fewer epochs per fold to keep CV fast
    cv_results = cross_validate(X_train, y_train, epochs=cv_epochs)

    # ── Full training ──────────────────────────────────────────────────
    print(f"\n  Full training (epochs={epochs}, class_weight=balanced, early_stop)...")
    clf = ThreatClassifier()
    history = clf.fit(
        X_train, y_train,
        epochs=epochs,
        class_weight="balanced",
        val_data=(X_val, y_val),
        patience=10,
    )

    # Validation report
    y_pred = clf.predict(X_val)
    print("\n  Validation classification report:")
    print(classification_report(y_val, y_pred, target_names=ATTACK_CATEGORIES, zero_division=0))

    os.makedirs("models", exist_ok=True)
    clf.save()
    print("  Saved → models/classifier.pt  models/scaler.pkl")

    # ── Save training history ──────────────────────────────────────────
    history_path = os.path.join("models", "training_history.json")
    with open(history_path, "w") as fh:
        json.dump(
            {
                "cv": cv_results,
                "train_loss": history["train_loss"],
                "val_loss":   history["val_loss"],
                "epochs_run": len(history["train_loss"]),
                "best_val_loss": min(history["val_loss"]) if history["val_loss"] else None,
            },
            fh,
            indent=2,
        )
    print(f"  Saved training history → {history_path}")

    return clf, X_train, y_train


# ---------------------------------------------------------------------------
# RL agent
# ---------------------------------------------------------------------------

def train_rl(X: np.ndarray, y: np.ndarray, n_episodes: int) -> None:
    print(f"\n{'='*60}")
    print(f"  Training D3QN RL Agent  ({n_episodes} episodes)")
    print(f"{'='*60}")
    print("  Algorithm: Double Dueling DQN + Prioritized Experience Replay")

    env   = HoneypotEnv(sessions=X, labels=y)
    agent = DDQNAgent(epsilon_decay=n_episodes * 2)
    rewards = train_dqn(env, agent, n_episodes=n_episodes)

    agent.save()
    print(f"\n  Saved → models/rl_policy.pt")
    print(f"  Final 50-ep avg reward : {np.mean(rewards[-50:]):+.3f}")
    print(f"  Best  50-ep avg reward : {max(np.mean(rewards[i:i+50]) for i in range(0, len(rewards), 50)):+.3f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HoneyIQ threat classifier + D3QN RL agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",        default="../honeyiq-attacker/data/sessions.csv")
    parser.add_argument("--epochs",      type=int, default=30)
    parser.add_argument("--rl-episodes", type=int, default=500)
    parser.add_argument("--no-cv",       action="store_true", help="Skip cross-validation")
    args = parser.parse_args()

    clf, X_train, y_train = train_classifier(args.data, args.epochs)
    train_rl(X_train, y_train, args.rl_episodes)
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
