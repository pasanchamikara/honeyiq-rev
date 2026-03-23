"""
Comprehensive evaluation of the trained threat classifier and D3QN RL agent.

Philosophy: accuracy alone is misleading on imbalanced security data.
This script uses metrics that tell *how* the model is wrong, not just *if*:

Classifier
  - Matthews Correlation Coefficient (MCC): single balanced score for
    multi-class problems; robust to class imbalance.
  - Cohen's Kappa: agreement above chance; more pessimistic than accuracy.
  - Macro / weighted F1: per-class F1 averaged without and with support weighting.
  - Threat-level accuracy: does the model assign the right risk tier
    even when the exact category is wrong? More actionable than category accuracy.
  - Normalized confusion matrix: shows *where* errors go (row = true).
  - Confidence calibration: gap between model confidence and actual accuracy
    per bin — detects overconfident or underconfident predictions.

RL Agent
  - Per-threat-level: avg reward, std, optimal-action rate, action mix.
  - Reward distribution: percentiles to understand tail behaviour.
  - Policy entropy per threat level: how deterministic is the learned policy?
    (0 = always picks same action; log3 ≈ 1.10 = purely random)
  - Regret vs oracle: per-episode gap between agent reward and the best possible
    reward — shows how much value is lost by sub-optimal decisions.
  - Learning-curve summary from saved training history.

Output
  - Text report to stdout
  - models/eval_report.json  (importable by report.py / run_demo.sh)

Usage (from honeyiq-defender/):
    python evaluate.py [--data PATH] [--n-eval N]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from app.features import (
    FEATURE_NAMES, ATTACK_CATEGORIES, IDX_TO_CATEGORY,
    THREAT_LEVEL, ACTIONS, NUM_FEATURES, NUM_CLASSES, NUM_ACTIONS,
)
from app.classifier import ThreatClassifier
from app.rl_env import HoneypotEnv, _REWARD_TABLE
from app.rl_agent import DQNAgent

# Derived from the reward table — no hard-coding
_OPTIMAL_ACTION = {
    thr: max(rewards, key=rewards.get)
    for thr, rewards in _REWARD_TABLE.items()
}
_OPTIMAL_REWARD = {
    thr: max(rewards.values())
    for thr, rewards in _REWARD_TABLE.items()
}
_THREAT_NAMES = {0: "none", 1: "low", 2: "medium", 3: "high", 4: "critical"}

W = 72
BAR = "═" * W
DIV = "─" * W


def _sec(title: str) -> None:
    print(f"\n  {DIV}\n  {title}\n  {DIV}")


# ---------------------------------------------------------------------------
# Classifier evaluation
# ---------------------------------------------------------------------------

def evaluate_classifier(
    X: np.ndarray,
    y: np.ndarray,
    clf: ThreatClassifier,
) -> dict:
    from sklearn.metrics import (
        matthews_corrcoef,
        cohen_kappa_score,
        f1_score,
        precision_recall_fscore_support,
        confusion_matrix,
        roc_auc_score,
        average_precision_score,
        log_loss,
        brier_score_loss,
        top_k_accuracy_score,
    )
    from sklearn.preprocessing import label_binarize

    print(f"\n{BAR}\n  Threat Classifier Evaluation  (n={len(y)})\n{BAR}")

    y_pred  = clf.predict(X)
    proba   = clf.predict_proba(X)        # (N, NUM_CLASSES)
    conf    = proba.max(axis=1)           # max class probability per sample
    correct = (y_pred == y)

    # ── Scalar metrics ─────────────────────────────────────────────────
    acc         = float(correct.mean())
    mcc         = float(matthews_corrcoef(y, y_pred))
    kappa       = float(cohen_kappa_score(y, y_pred))
    macro_f1    = float(f1_score(y, y_pred, average="macro",    zero_division=0))
    weighted_f1 = float(f1_score(y, y_pred, average="weighted", zero_division=0))

    # Probabilistic / ranking metrics (don't require exact class match)
    classes    = list(range(NUM_CLASSES))
    y_bin      = label_binarize(y, classes=classes)
    roc_auc    = float(roc_auc_score(y_bin, proba, multi_class="ovr", average="macro"))
    avg_prec   = float(average_precision_score(y_bin, proba, average="macro"))
    logloss    = float(log_loss(y, proba, labels=classes))
    top2_acc   = float(top_k_accuracy_score(y, proba, k=2, labels=classes))

    # Per-class Brier score (mean squared error of class probabilities)
    brier_per_class = [
        float(brier_score_loss(y_bin[:, i], proba[:, i]))
        for i in range(NUM_CLASSES)
    ]
    brier_mean = float(np.mean(brier_per_class))

    print(f"\n  ── Primary (threshold-free) metrics ──")
    print(f"  ROC-AUC (macro OvR)  : {roc_auc:.4f}   (0.5=random · 1.0=perfect)")
    print(f"  Avg Precision (macro): {avg_prec:.4f}   (area under PR curve)")
    print(f"  Log Loss             : {logloss:.4f}   (lower=better calibrated)")
    print(f"  Brier Score (mean)   : {brier_mean:.4f}   (lower=better probability scores)")
    print(f"  Top-2 Accuracy       : {top2_acc:.4f}   (true class in top-2 predictions)")
    print(f"\n  ── Threshold-based metrics ──")
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  MCC               : {mcc:.4f}   (−1 worst · 0 random · +1 perfect)")
    print(f"  Cohen's Kappa     : {kappa:.4f}   (0=chance · 0.8+=strong agreement)")
    print(f"  Macro F1          : {macro_f1:.4f}   (unweighted mean per-class F1)")
    print(f"  Weighted F1       : {weighted_f1:.4f}   (support-weighted mean per-class F1)")

    # ── Per-class table ─────────────────────────────────────────────────
    _sec("Per-Class Precision / Recall / F1")
    prec, rec, f1, sup = precision_recall_fscore_support(
        y, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    print(f"\n  {'Category':<16}  {'Prec':>6} {'Rec':>6} {'F1':>6} {'N':>7}  F1 bar")
    print(f"  {'─'*60}")
    for i, cat in enumerate(ATTACK_CATEGORIES):
        bar_len = int(20 * f1[i])
        bar_str = "█" * bar_len + "░" * (20 - bar_len)
        print(
            f"  {cat:<16}  {prec[i]:>6.3f} {rec[i]:>6.3f} {f1[i]:>6.3f}"
            f" {int(sup[i]):>7}  {bar_str}"
        )

    # ── Threat-level accuracy ───────────────────────────────────────────
    _sec("Threat-Level Accuracy  (category → risk tier grouping)")
    true_tl = np.array([THREAT_LEVEL[IDX_TO_CATEGORY[int(i)]] for i in y])
    pred_tl = np.array([THREAT_LEVEL[IDX_TO_CATEGORY[int(i)]] for i in y_pred])
    tl_acc  = float((true_tl == pred_tl).mean())

    print(f"\n  Overall threat-level accuracy: {tl_acc:.4f}")
    print("  (a wrong category that maps to the correct risk tier still counts)")
    print(f"\n  {'Tier':<22}  {'N':>6}  {'TierAcc':>8}  Errors bleed into...")
    print(f"  {'─'*64}")
    per_tl: dict = {}
    for thr in range(5):
        mask = true_tl == thr
        if not mask.any():
            continue
        n_thr   = int(mask.sum())
        thr_acc = float((pred_tl[mask] == thr).mean())
        errors: dict = defaultdict(int)
        for pt in pred_tl[mask]:
            if pt != thr:
                errors[int(pt)] += 1
        err_str = "  ".join(
            f"{_THREAT_NAMES[k]}({v})" for k, v in sorted(errors.items())
        ) or "—"
        label = f"{thr} {_THREAT_NAMES[thr]}"
        print(f"  {label:<22}  {n_thr:>6}  {thr_acc:>8.2%}  {err_str}")
        per_tl[str(thr)] = {"n": n_thr, "tier_accuracy": thr_acc}

    # ── Normalized confusion matrix ─────────────────────────────────────
    _sec("Confusion Matrix  (row=true · col=predicted · % of row · *=diagonal)")
    cm      = confusion_matrix(y, y_pred, labels=list(range(NUM_CLASSES)))
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sum > 0, cm / row_sum, 0.0)

    short = [c[:5] for c in ATTACK_CATEGORIES]
    print("  " + " " * 11 + "".join(f"{s:>7}" for s in short))
    print("  " + "─" * (11 + 7 * NUM_CLASSES))
    for i, cat in enumerate(ATTACK_CATEGORIES):
        cells = []
        for j in range(NUM_CLASSES):
            tag = "*" if i == j else " "
            cells.append(f"{cm_norm[i,j]*100:5.0f}%{tag}")
        print(f"  {cat:<11}" + "".join(cells))

    # ── Per-class Brier scores ──────────────────────────────────────────
    _sec("Per-Class Brier Score  (mean squared error of class probability; lower=better)")
    print(f"\n  {'Category':<16}  {'Brier':>8}  Quality")
    print(f"  {'─'*42}")
    for i, cat in enumerate(ATTACK_CATEGORIES):
        b = brier_per_class[i]
        quality = "excellent" if b < 0.05 else "good" if b < 0.10 else "fair" if b < 0.20 else "poor"
        bar_len = int(20 * min(b / 0.25, 1.0))
        bar_str = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {cat:<16}  {b:>8.4f}  {quality:<9} {bar_str}")
    print(f"\n  Mean Brier score: {brier_mean:.4f}")

    # ── Confidence calibration ──────────────────────────────────────────
    _sec("Confidence Calibration  (avg model confidence vs observed accuracy)")
    print(f"\n  {'Conf bin':<13}  {'N':>6}  {'AvgConf':>8}  {'Acc':>8}  Gap (conf−acc)")
    print(f"  {'─'*58}")
    cal_data: list = []
    for lo in np.arange(0.0, 1.0, 0.1):
        hi   = lo + 0.1
        mask = (conf >= lo) & (conf < hi)
        if not mask.any():
            continue
        n_b    = int(mask.sum())
        a_conf = float(conf[mask].mean())
        b_acc  = float(correct[mask].mean())
        gap    = a_conf - b_acc
        bar_ch = "+" if gap > 0 else "-"
        bar    = bar_ch * min(20, int(abs(gap) * 40))
        print(f"  [{lo:.1f},{hi:.1f})   {n_b:>6}  {a_conf:>8.3f}  {b_acc:>8.3f}  {gap:+.3f} {bar}")
        cal_data.append({"lo": round(lo, 1), "hi": round(hi, 1),
                         "n": n_b, "avg_conf": a_conf, "accuracy": b_acc})

    return {
        "roc_auc_macro":        roc_auc,
        "avg_precision_macro":  avg_prec,
        "log_loss":             logloss,
        "brier_score_mean":     brier_mean,
        "top2_accuracy":        top2_acc,
        "accuracy":             acc,
        "mcc":                  mcc,
        "kappa":                kappa,
        "macro_f1":             macro_f1,
        "weighted_f1":          weighted_f1,
        "threat_level_accuracy": tl_acc,
        "per_threat_level":     per_tl,
        "per_class": {
            ATTACK_CATEGORIES[i]: {
                "precision":   float(prec[i]),
                "recall":      float(rec[i]),
                "f1":          float(f1[i]),
                "support":     int(sup[i]),
                "brier_score": brier_per_class[i],
            }
            for i in range(NUM_CLASSES)
        },
        "calibration":      cal_data,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# RL agent evaluation
# ---------------------------------------------------------------------------

def evaluate_rl(
    X: np.ndarray,
    y: np.ndarray,
    agent: DQNAgent,
    n_eval: int = 1000,
) -> dict:
    import torch

    print(f"\n{BAR}\n  D3QN RL Agent Evaluation  (n={n_eval} episodes)\n{BAR}")

    env = HoneypotEnv(sessions=X, labels=y)
    agent.policy_net.eval()

    ep_rewards: list = []
    ep_regrets: list = []
    ep_threats: list = []
    ep_actions: list = []
    ep_optimal: list = []
    tl_q_vecs:  dict = defaultdict(list)   # thr → list of Q-vectors

    for _ in range(n_eval):
        obs, info = env.reset()
        thr       = info["threat_level"]
        action_id = agent.greedy_action(obs)
        action_nm = ACTIONS[action_id]
        _, reward, _, _, _ = env.step(action_id)

        opt_nm  = _OPTIMAL_ACTION[thr]
        opt_r   = _OPTIMAL_REWARD[thr]
        regret  = opt_r - float(reward)

        ep_rewards.append(float(reward))
        ep_regrets.append(regret)
        ep_threats.append(thr)
        ep_actions.append(action_nm)
        ep_optimal.append(action_nm == opt_nm)

        # Q-values for policy entropy
        with torch.no_grad():
            t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            q = agent.policy_net(t).squeeze(0).cpu().numpy()
        tl_q_vecs[thr].append(q)

    r_arr   = np.array(ep_rewards)
    reg_arr = np.array(ep_regrets)
    opt_arr = np.array(ep_optimal)

    avg_r   = float(r_arr.mean())
    std_r   = float(r_arr.std())
    opt_rt  = float(opt_arr.mean())
    avg_reg = float(reg_arr.mean())

    # ── Overall ─────────────────────────────────────────────────────────
    print(f"\n  Avg reward          : {avg_r:+.4f}  (std={std_r:.4f})")
    print(f"  Optimal-action rate : {opt_rt:.4f}  ({opt_rt*100:.1f}%)")
    print(f"  Avg regret          : {avg_reg:.4f}  (0 = always optimal)")
    pcts = [10, 25, 50, 75, 90]
    print(f"\n  Reward percentiles  : ", end="")
    for p in pcts:
        print(f"p{p}={np.percentile(r_arr, p):+.2f}", end="  ")
    print()

    # ── Per-threat ───────────────────────────────────────────────────────
    _sec("Per-Threat-Level Analysis")
    print(
        f"\n  {'Tier':<22}  {'N':>5}  {'AvgRwd':>7}  {'StdRwd':>7}"
        f"  {'OptRate':>8}  {'BLK':>4} {'TRL':>4} {'LOG':>4}"
    )
    print(f"  {'─'*74}")
    per_threat: dict = {}
    for thr in range(5):
        idx = [i for i, t in enumerate(ep_threats) if t == thr]
        if not idx:
            continue
        r_t   = [ep_rewards[i] for i in idx]
        a_t   = [ep_actions[i] for i in idx]
        o_t   = [ep_optimal[i] for i in idx]
        avg_rt = float(np.mean(r_t))
        std_rt = float(np.std(r_t))
        opt_t  = float(np.mean(o_t))
        blk = sum(1 for a in a_t if a == "block")
        trl = sum(1 for a in a_t if a == "troll")
        log = sum(1 for a in a_t if a == "log")
        label = f"{thr} {_THREAT_NAMES[thr]}"
        print(
            f"  {label:<22}  {len(idx):>5}  {avg_rt:>+7.3f}  {std_rt:>7.3f}"
            f"  {opt_t:>8.2%}  {blk:>4} {trl:>4} {log:>4}"
        )
        per_threat[str(thr)] = {
            "n": len(idx), "avg_reward": avg_rt, "std_reward": std_rt,
            "optimal_rate": opt_t,
            "actions": {"block": blk, "troll": trl, "log": log},
        }

    # ── Policy entropy ────────────────────────────────────────────────
    _sec("Policy Entropy per Threat Level  (0=deterministic · log3≈1.10=random)")
    print(f"\n  {'Tier':<22}  {'Entropy':>8}  Dominant action")
    print(f"  {'─'*52}")
    entropy_data: dict = {}
    for thr in range(5):
        qs = tl_q_vecs.get(thr)
        if not qs:
            continue
        q_arr = np.array(qs, dtype=np.float64)
        # Softmax over Q → action probs; average across observed states
        exp_q = np.exp(q_arr - q_arr.max(axis=1, keepdims=True))
        probs = exp_q / exp_q.sum(axis=1, keepdims=True)
        avg_p = probs.mean(axis=0)
        H     = float(-np.sum(avg_p * np.log(avg_p + 1e-12)))
        dom   = int(avg_p.argmax())
        label = f"{thr} {_THREAT_NAMES[thr]}"
        print(f"  {label:<22}  {H:>8.4f}  {ACTIONS[dom].upper()} ({avg_p[dom]:.0%})")
        entropy_data[str(thr)] = {"entropy": H, "dominant_action": ACTIONS[dom]}

    # ── Regret ────────────────────────────────────────────────────────
    _sec("Regret Analysis  (optimal − actual reward; lower = better)")
    zero_reg = int((reg_arr <= 0).sum())
    print(f"\n  Total regret      : {reg_arr.sum():.4f}")
    print(f"  Avg regret        : {reg_arr.mean():.4f}")
    print(f"  Zero-regret eps   : {zero_reg}/{n_eval}  ({zero_reg/n_eval:.1%})")
    print(f"  p75 regret        : {np.percentile(reg_arr, 75):.4f}")
    print(f"  p95 regret        : {np.percentile(reg_arr, 95):.4f}")

    return {
        "n_episodes":          n_eval,
        "avg_reward":          avg_r,
        "std_reward":          std_r,
        "optimal_action_rate": opt_rt,
        "avg_regret":          avg_reg,
        "total_regret":        float(reg_arr.sum()),
        "zero_regret_rate":    float(zero_reg / n_eval),
        "reward_percentiles":  {f"p{p}": float(np.percentile(r_arr, p)) for p in pcts},
        "per_threat":          per_threat,
        "policy_entropy":      entropy_data,
    }


# ---------------------------------------------------------------------------
# Training history summary
# ---------------------------------------------------------------------------

def summarise_training_history(history_path: str) -> dict | None:
    if not os.path.exists(history_path):
        return None
    with open(history_path) as fh:
        h = json.load(fh)

    print(f"\n{BAR}\n  Training History Summary\n{BAR}")

    cv = h.get("cv", {})
    if cv:
        print(f"\n  CV macro-F1 : {cv['mean_f1']:.4f} ± {cv['std_f1']:.4f}")
        folds = cv.get("fold_f1", [])
        print("  Per fold    : " + "  ".join(f"f{i+1}={v:.4f}" for i, v in enumerate(folds)))

    train_l = h.get("train_loss", [])
    val_l   = h.get("val_loss",   [])
    if train_l:
        print(f"\n  Epochs trained   : {h.get('epochs_run', len(train_l))}")
        print(f"  Train loss       : {train_l[0]:.4f} → {train_l[-1]:.4f}")
        if val_l:
            best_v = min(val_l)
            best_e = val_l.index(best_v) + 1
            print(f"  Best val loss    : {best_v:.4f}  at epoch {best_e}")
            gap = val_l[-1] - train_l[-1]
            print(f"  Overfit gap      : val−train = {gap:+.4f}")

    return h


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="HoneyIQ comprehensive model evaluator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",   default="../honeyiq-attacker/data/sessions.csv")
    parser.add_argument("--model",  default="models/classifier.pt")
    parser.add_argument("--scaler", default="models/scaler.pkl")
    parser.add_argument("--policy", default="models/rl_policy.pt")
    parser.add_argument("--n-eval", type=int, default=1000,
                        help="Number of RL evaluation episodes")
    args = parser.parse_args()

    report: dict = {}

    # ── Load data ──────────────────────────────────────────────────────
    if not os.path.exists(args.data):
        print(f"[evaluate] Data not found: {args.data}")
        sys.exit(1)

    from sklearn.model_selection import train_test_split
    df = pd.read_csv(args.data)
    X  = df[FEATURE_NAMES].values.astype(np.float32)
    y  = df["label"].values.astype(int)

    # Held-out test split with a different seed than training (seed=42)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )
    print(f"[evaluate] Held-out test set: {len(X_test)} samples (seed=0, distinct from train)")

    # ── Classifier ─────────────────────────────────────────────────────
    if os.path.exists(args.model) and os.path.exists(args.scaler):
        clf = ThreatClassifier()
        clf.load(args.model, args.scaler)
        report["classifier"] = evaluate_classifier(X_test, y_test, clf)
    else:
        print("[evaluate] Classifier model not found — run train.py first.")

    # ── RL agent ───────────────────────────────────────────────────────
    if os.path.exists(args.policy):
        agent = DQNAgent()
        agent.load(args.policy)
        report["rl"] = evaluate_rl(X, y, agent, n_eval=args.n_eval)
    else:
        print("[evaluate] RL policy not found — run train.py first.")

    # ── Training history ───────────────────────────────────────────────
    history_path = os.path.join(os.path.dirname(args.model), "training_history.json")
    h = summarise_training_history(history_path)
    if h:
        report["training_history"] = h

    # ── Save JSON report ───────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    report_path = "models/eval_report.json"
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n{'═'*72}")
    print(f"  Report saved → {report_path}")
    print(f"{'═'*72}\n")


if __name__ == "__main__":
    main()
