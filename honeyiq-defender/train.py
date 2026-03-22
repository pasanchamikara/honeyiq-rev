"""
Train the threat classifier and RL agent.

Usage (from honeyiq-defender/):
    python train.py [--data PATH] [--epochs N] [--rl-episodes N]
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.dirname(__file__))
from app.features import FEATURE_NAMES, ATTACK_CATEGORIES, THREAT_LEVEL, IDX_TO_CATEGORY
from app.classifier import ThreatClassifier
from app.rl_env import HoneypotEnv
from app.rl_agent import DQNAgent, train_dqn


def train_classifier(data_path: str, epochs: int, val_size: float = 0.2):
    print(f"\n=== Training Threat Classifier ===")
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}  Val: {len(X_val)}")

    clf = ThreatClassifier()
    clf.fit(X_train, y_train, epochs=epochs)

    y_pred = clf.predict(X_val)
    print("\nValidation report:")
    print(classification_report(y_val, y_pred, target_names=ATTACK_CATEGORIES))

    os.makedirs("models", exist_ok=True)
    clf.save()
    print("Saved classifier to models/classifier.pt + models/scaler.pkl")
    return clf, X_train, y_train


def train_rl(X: np.ndarray, y: np.ndarray, n_episodes: int):
    print(f"\n=== Training RL Agent ({n_episodes} episodes) ===")

    # Scale features the same way the classifier does (use raw here;
    # the env receives raw features identical to what the API receives)
    env = HoneypotEnv(sessions=X, labels=y)
    agent = DQNAgent()
    rewards = train_dqn(env, agent, n_episodes=n_episodes)

    agent.save()
    print(f"Saved RL policy to models/rl_policy.pt")
    print(f"Final 50-episode avg reward: {np.mean(rewards[-50:]):+.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../honeyiq-attacker/data/sessions.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--rl-episodes", type=int, default=500)
    args = parser.parse_args()

    clf, X_train, y_train = train_classifier(args.data, args.epochs)
    train_rl(X_train, y_train, args.rl_episodes)
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
