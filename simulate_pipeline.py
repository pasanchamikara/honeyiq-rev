#!/usr/bin/env python3
"""
HoneyIQ Simulation Pipeline.

Drives synthetic attack sessions through the full pipeline without needing
live OpenCanary logs:

  attacker /sample  →  feature vector + true label
  defender /decide  →  predicted category + RL action
  adjuster /adjust  →  honeypot config update

All events are recorded to a timestamped CSV for post-run analysis with
report.py.

Usage:
    python simulate_pipeline.py [options]

Options:
    --sessions N      Number of sessions to simulate (default: 200)
    --delay SECS      Pause between sessions, e.g. 0.05 (default: 0)
    --output PATH     CSV output path (default: data/run_<timestamp>.csv)
    --category CAT    Only simulate sessions of this attack category
    --dry-run         Skip adjuster calls (classify + decide only)
    --no-wait         Skip service health check on startup

Environment variables (override service URLs):
    ATTACKER_URL   default: http://localhost:8001
    DEFENDER_URL   default: http://localhost:8002
    ADJUSTER_URL   default: http://localhost:8003
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import requests

ATTACKER_URL = os.environ.get("ATTACKER_URL", "http://localhost:8001")
DEFENDER_URL = os.environ.get("DEFENDER_URL", "http://localhost:8002")
ADJUSTER_URL = os.environ.get("ADJUSTER_URL", "http://localhost:8003")

REQUEST_TIMEOUT = 10

# Maps threat_level → the action with the highest reward in HoneypotEnv
_OPTIMAL_ACTION = {0: "log", 1: "log", 2: "troll", 3: "block", 4: "block"}

CSV_FIELDS = [
    "timestamp", "session_idx",
    "true_cat", "true_label", "true_threat",
    "predicted_cat", "predicted_label", "predicted_threat",
    "confidence", "action", "action_id",
    "correct_cls", "correct_action",
    "sample_ms", "decide_ms", "adjust_ms",
    "adjust_ok",
]


# ---------------------------------------------------------------------------
# Service health check
# ---------------------------------------------------------------------------

def wait_for_services(max_retries: int = 30, delay: float = 2.0) -> None:
    """Block until all three services respond, then verify models are loaded."""
    endpoints = {
        "attacker": f"{ATTACKER_URL}/categories",
        "defender": f"{DEFENDER_URL}/health",
        "adjuster": f"{ADJUSTER_URL}/health",
    }
    for name, url in endpoints.items():
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(url, timeout=REQUEST_TIMEOUT)
                if r.status_code == 200:
                    print(f"  [ok] {name}  ({url})")
                    break
            except requests.RequestException:
                pass
            print(f"  [..] {name} — waiting ({attempt}/{max_retries})")
            time.sleep(delay)
        else:
            print(f"[simulate] ERROR: {name} unreachable — is it running?", file=sys.stderr)
            sys.exit(1)

    # Warn if defender models are missing (will return 503 on /decide)
    try:
        h = requests.get(f"{DEFENDER_URL}/health", timeout=REQUEST_TIMEOUT).json()
        if not h.get("classifier_loaded"):
            print(
                "\n[simulate] WARNING: defender classifier not loaded.\n"
                "  Run: cd honeyiq-defender && python train.py\n",
                file=sys.stderr,
            )
        if not h.get("rl_loaded"):
            print(
                "[simulate] WARNING: RL policy not loaded — defender will use random actions.\n",
                file=sys.stderr,
            )
    except requests.RequestException:
        pass


# ---------------------------------------------------------------------------
# Simulation loop
# ---------------------------------------------------------------------------

def run_simulation(
    n_sessions: int,
    delay: float,
    output_path: Path,
    category: str | None,
    dry_run: bool,
) -> list[dict]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, int] = defaultdict(int)
    results: list[dict] = []
    correct_cls = 0
    correct_act = 0

    with output_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for idx in range(1, n_sessions + 1):
            row: dict = {"session_idx": idx, "adjust_ok": 1, "adjust_ms": 0}

            # ── 1. Sample a synthetic session ──────────────────────────────
            t0 = time.perf_counter()
            try:
                params: dict = {}
                if category:
                    params["attack_cat"] = category
                r = requests.get(
                    f"{ATTACKER_URL}/sample", params=params, timeout=REQUEST_TIMEOUT
                )
                r.raise_for_status()
                sample = r.json()
            except requests.RequestException as exc:
                print(f"[simulate] attacker /sample error: {exc}", file=sys.stderr)
                continue
            row["sample_ms"] = round((time.perf_counter() - t0) * 1000, 1)

            row["true_cat"] = sample["attack_cat"]
            row["true_label"] = sample["label"]
            row["true_threat"] = sample["threat_level"]

            # ── 2. Classify + RL action decision ───────────────────────────
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"{DEFENDER_URL}/decide",
                    json={"features": sample["features"]},
                    timeout=REQUEST_TIMEOUT,
                )
                r.raise_for_status()
                decision = r.json()
            except requests.RequestException as exc:
                print(f"[simulate] defender /decide error: {exc}", file=sys.stderr)
                continue
            row["decide_ms"] = round((time.perf_counter() - t0) * 1000, 1)

            row["predicted_cat"] = decision["attack_cat"]
            row["predicted_label"] = decision["label"]
            row["predicted_threat"] = decision["threat_level"]
            row["confidence"] = round(decision["confidence"], 4)
            row["action"] = decision["action"]
            row["action_id"] = decision["action_id"]

            cls_ok = row["true_cat"] == row["predicted_cat"]
            act_ok = row["action"] == _OPTIMAL_ACTION.get(row["true_threat"], "log")
            row["correct_cls"] = int(cls_ok)
            row["correct_action"] = int(act_ok)
            if cls_ok:
                correct_cls += 1
            if act_ok:
                correct_act += 1

            # ── 3. Apply action to honeypot ────────────────────────────────
            if not dry_run:
                t0 = time.perf_counter()
                try:
                    # Use distinct fake IPs so the adjuster tracks blocked ranges
                    fake_ip = f"10.{(idx // 255) % 256}.{idx % 255}.{(idx * 7) % 256}"
                    r = requests.post(
                        f"{ADJUSTER_URL}/adjust",
                        json={
                            "action": decision["action"],
                            "source_ip": fake_ip,
                            "session_id": f"sim-{idx:05d}",
                            # Don't attempt an actual daemon reload during simulation
                            "reload": False,
                        },
                        timeout=REQUEST_TIMEOUT,
                    )
                    r.raise_for_status()
                except requests.RequestException as exc:
                    print(f"[simulate] adjuster /adjust error: {exc}", file=sys.stderr)
                    row["adjust_ok"] = 0
                row["adjust_ms"] = round((time.perf_counter() - t0) * 1000, 1)

            row["timestamp"] = datetime.utcnow().isoformat()

            writer.writerow(row)
            fh.flush()
            results.append(row)
            stats[row["action"]] += 1

            # ── Live progress ──────────────────────────────────────────────
            acc = 100 * correct_cls / idx
            opt = 100 * correct_act / idx
            mark = "✓" if cls_ok else "✗"
            print(
                f"[{idx:4d}/{n_sessions}] "
                f"{row['true_cat']:<14} → {row['predicted_cat']:<14} {mark} "
                f"thr={row['predicted_threat']} conf={row['confidence']:.2f} "
                f"→ {row['action'].upper():<5} | "
                f"acc={acc:.0f}% opt={opt:.0f}% "
                f"B={stats['block']} T={stats['troll']} L={stats['log']}"
            )

            if delay:
                time.sleep(delay)

    return results


# ---------------------------------------------------------------------------
# End-of-run summary
# ---------------------------------------------------------------------------

def print_summary(results: list[dict], elapsed: float, output_path: Path) -> None:
    if not results:
        print("\n[simulate] No results to summarise.")
        return

    n = len(results)
    correct_cls = sum(r["correct_cls"] for r in results)
    correct_act = sum(r["correct_action"] for r in results)

    action_counts: dict[str, int] = defaultdict(int)
    for r in results:
        action_counts[r["action"]] += 1

    # Per-category stats
    cat_stats: dict = defaultdict(
        lambda: {"n": 0, "correct": 0, "conf_sum": 0.0, "actions": defaultdict(int)}
    )
    for r in results:
        cs = cat_stats[r["true_cat"]]
        cs["n"] += 1
        cs["correct"] += r["correct_cls"]
        cs["conf_sum"] += r["confidence"]
        cs["actions"][r["action"]] += 1

    sep = "═" * 72
    print(f"\n{sep}")
    print("  HoneyIQ Pipeline Run — Summary")
    print(sep)
    print(f"  Sessions   : {n}")
    print(f"  Duration   : {elapsed:.1f}s  ({n / elapsed:.1f} sess/s)")
    print(f"  Classifier accuracy  : {100 * correct_cls / n:.1f}%  ({correct_cls}/{n})")
    print(f"  Optimal-action rate  : {100 * correct_act / n:.1f}%  ({correct_act}/{n})")
    print()

    # Action split
    blk = action_counts.get("block", 0)
    trl = action_counts.get("troll", 0)
    log = action_counts.get("log", 0)
    print(
        f"  Actions:  BLOCK {blk} ({100*blk/n:.0f}%)  "
        f"TROLL {trl} ({100*trl/n:.0f}%)  "
        f"LOG {log} ({100*log/n:.0f}%)"
    )
    print()

    # Per-category table
    hdr = (
        f"  {'Category':<16} {'N':>5} {'Acc':>6} {'AvgConf':>8}"
        f"  {'BLK':>4} {'TRL':>4} {'LOG':>4}"
    )
    print(hdr)
    print("  " + "─" * 56)
    for cat in sorted(cat_stats, key=lambda c: cat_stats[c]["n"], reverse=True):
        cs = cat_stats[cat]
        nc = cs["n"]
        acc = 100 * cs["correct"] / nc
        avg_conf = cs["conf_sum"] / nc
        blk = cs["actions"].get("block", 0)
        trl = cs["actions"].get("troll", 0)
        lg = cs["actions"].get("log", 0)
        print(
            f"  {cat:<16} {nc:>5} {acc:>5.0f}% {avg_conf:>8.3f}"
            f"  {blk:>4} {trl:>4} {lg:>4}"
        )

    print()
    print(f"  Results saved → {output_path}")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="HoneyIQ simulation pipeline — drive synthetic sessions end-to-end",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sessions", type=int, default=200, help="Number of sessions to simulate"
    )
    parser.add_argument(
        "--delay", type=float, default=0.0, help="Seconds to pause between sessions"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="CSV output path (default: data/run_<timestamp>.csv)",
    )
    parser.add_argument(
        "--category", default=None, help="Restrict to one attack category"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Skip adjuster /adjust calls"
    )
    parser.add_argument(
        "--no-wait", action="store_true", help="Skip service health check"
    )
    args = parser.parse_args()

    if not args.no_wait:
        print("[simulate] Waiting for services...")
        wait_for_services()

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_path = Path(args.output) if args.output else Path(f"data/run_{ts}.csv")

    print(f"\n[simulate] {args.sessions} sessions → {output_path}")
    if args.dry_run:
        print("[simulate] dry-run: adjuster calls skipped")
    if args.category:
        print(f"[simulate] category filter: {args.category}")
    print()

    t_start = time.perf_counter()
    results = run_simulation(
        n_sessions=args.sessions,
        delay=args.delay,
        output_path=output_path,
        category=args.category,
        dry_run=args.dry_run,
    )
    elapsed = time.perf_counter() - t_start

    print_summary(results, elapsed, output_path)


if __name__ == "__main__":
    main()
