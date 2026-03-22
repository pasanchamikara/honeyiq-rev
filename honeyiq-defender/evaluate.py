"""
Evaluate saved classifier and RL agent.

Usage:
    python evaluate.py [--data PATH] [--model models/classifier.pt]
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from app.features import FEATURE_NAMES, ATTACK_CATEGORIES, IDX_TO_CATEGORY, THREAT_LEVEL, ACTIONS
from app.classifier import ThreatClassifier
from app.rl_env import HoneypotEnv
from app.rl_agent import DQNAgent


def evaluate_classifier(data_path: str, model_path: str, scaler_path: str):
    print("\n=== Classifier Evaluation ===")
    df = pd.read_csv(data_path)
    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(int)

    clf = ThreatClassifier()
    clf.load(model_path, scaler_path)
    y_pred = clf.predict(X)

    print(classification_report(y, y_pred, target_names=ATTACK_CATEGORIES))
    cm = confusion_matrix(y, y_pred)
    accuracy = (y == y_pred).mean()
    print(f"Accuracy: {accuracy:.4f}")
    return accuracy


def evaluate_rl(data_path: str, policy_path: str, n_episodes: int = 200):
    print("\n=== RL Agent Evaluation ===")
    df = pd.read_csv(data_path)
    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(int)

    env = HoneypotEnv(sessions=X, labels=y)
    agent = DQNAgent()
    agent.load(policy_path)

    total_rewards = []
    action_counts = {a: 0 for a in ACTIONS.values()}
    optimal_count = 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        action = agent.greedy_action(obs)
        _, reward, _, _, info = env.step(action)
        total_rewards.append(reward)
        action_counts[info["action"]] += 1
        if action == env.optimal_action():
            optimal_count += 1

    avg_reward = np.mean(total_rewards)
    optimal_pct = optimal_count / n_episodes * 100
    print(f"Avg reward over {n_episodes} episodes: {avg_reward:+.3f}")
    print(f"Optimal action rate: {optimal_pct:.1f}%")
    print(f"Action distribution: {action_counts}")
    return avg_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../honeyiq-attacker/data/sessions.csv")
    parser.add_argument("--model", default="models/classifier.pt")
    parser.add_argument("--scaler", default="models/scaler.pkl")
    parser.add_argument("--policy", default="models/rl_policy.pt")
    parser.add_argument("--rl-episodes", type=int, default=200)
    args = parser.parse_args()

    if os.path.exists(args.model):
        evaluate_classifier(args.data, args.model, args.scaler)
    else:
        print(f"Classifier model not found at {args.model}. Skipping.")

    if os.path.exists(args.policy):
        evaluate_rl(args.data, args.policy, args.rl_episodes)
    else:
        print(f"RL policy not found at {args.policy}. Skipping.")


if __name__ == "__main__":
    main()
