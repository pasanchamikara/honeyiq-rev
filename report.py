#!/usr/bin/env python3
"""
HoneyIQ Pipeline Run Report.

Reads a CSV produced by simulate_pipeline.py (or pipeline.py) and prints
a detailed analysis of:
  - Classification accuracy and per-category breakdown
  - RL action distribution and optimal-action rate
  - Intrusion tracking: how each threat level was handled
  - Top misclassification pairs
  - Defender latency stats

Usage:
    python report.py                     # most recent run in data/
    python report.py --latest            # same as above
    python report.py --file data/run_X.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pct(num: int | float, denom: int | float) -> float:
    return 0.0 if denom == 0 else 100 * num / denom


def _int(row: dict, key: str) -> int:
    try:
        return int(row.get(key) or 0)
    except (ValueError, TypeError):
        return 0


def _float(row: dict, key: str) -> float:
    try:
        return float(row.get(key) or 0)
    except (ValueError, TypeError):
        return 0.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def find_latest(data_dir: Path) -> Path:
    runs = sorted(
        data_dir.glob("run_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not runs:
        print(f"[report] No run_*.csv files found in {data_dir}", file=sys.stderr)
        sys.exit(1)
    return runs[0]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(rows: list[dict], path: Path) -> None:
    n = len(rows)
    if n == 0:
        print("[report] Empty file.")
        return

    correct_cls = sum(_int(r, "correct_cls") for r in rows)
    correct_act = sum(_int(r, "correct_action") for r in rows)

    # Action totals
    action_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        action_counts[r.get("action", "?")] += 1

    # Per-true-category stats
    cat_stats: dict = defaultdict(lambda: {
        "n": 0, "correct_cls": 0, "conf_sum": 0.0,
        "threat_sum": 0, "actions": defaultdict(int),
        "predicted": defaultdict(int),
    })
    for r in rows:
        tc = r.get("true_cat", "?")
        cs = cat_stats[tc]
        cs["n"] += 1
        cs["correct_cls"] += _int(r, "correct_cls")
        cs["conf_sum"] += _float(r, "confidence")
        cs["threat_sum"] += _int(r, "true_threat")
        cs["actions"][r.get("action", "?")] += 1
        cs["predicted"][r.get("predicted_cat", "?")] += 1

    # Threat-level × action matrix
    threat_actions: dict = defaultdict(lambda: defaultdict(int))
    for r in rows:
        threat_actions[_int(r, "true_threat")][r.get("action", "?")] += 1

    # Latency stats from defender
    decide_ms = [_float(r, "decide_ms") for r in rows if _float(r, "decide_ms") > 0]
    avg_ms = sum(decide_ms) / len(decide_ms) if decide_ms else 0.0
    max_ms = max(decide_ms) if decide_ms else 0.0
    p95_ms = sorted(decide_ms)[int(0.95 * len(decide_ms))] if len(decide_ms) > 1 else 0.0

    W = 74
    BAR = "═" * W
    DIV = "─" * W

    # ── Header ───────────────────────────────────────────────────────────────
    print(f"\n{BAR}")
    print(f"  HoneyIQ Pipeline Analysis   ←  {path.name}")
    print(BAR)
    print(f"  Sessions processed    : {n}")
    print(f"  Classifier accuracy   : {_pct(correct_cls, n):.1f}%  ({correct_cls}/{n})")
    print(f"  Optimal-action rate   : {_pct(correct_act, n):.1f}%  ({correct_act}/{n})")
    print(f"  Defender latency      : avg {avg_ms:.0f} ms  p95 {p95_ms:.0f} ms  max {max_ms:.0f} ms")
    print()

    # ── Action distribution ───────────────────────────────────────────────────
    print(f"  {DIV}")
    print("  Action Distribution (honeypot responses)")
    print(f"  {DIV}")
    for act in ("block", "troll", "log"):
        cnt = action_counts.get(act, 0)
        bar_len = int(36 * cnt / n) if n else 0
        bar_str = "█" * bar_len
        print(f"  {act.upper():<6}  {cnt:>5}  ({_pct(cnt, n):>5.1f}%)  {bar_str}")
    print()

    # ── Per-category breakdown ────────────────────────────────────────────────
    print(f"  {DIV}")
    print("  Per-Category Breakdown")
    print(f"  {DIV}")
    hdr = (
        f"  {'Category':<16} {'N':>5} {'Acc':>6} {'Conf':>6} {'AvgThr':>7}"
        f"  {'BLK':>4} {'TRL':>4} {'LOG':>4}"
    )
    print(hdr)
    print("  " + "─" * 60)
    for cat in sorted(cat_stats, key=lambda c: cat_stats[c]["n"], reverse=True):
        cs = cat_stats[cat]
        nc = cs["n"]
        acc = _pct(cs["correct_cls"], nc)
        avg_conf = cs["conf_sum"] / nc
        avg_thr = cs["threat_sum"] / nc
        blk = cs["actions"].get("block", 0)
        trl = cs["actions"].get("troll", 0)
        lg = cs["actions"].get("log", 0)
        print(
            f"  {cat:<16} {nc:>5} {acc:>5.0f}% {avg_conf:>6.3f} {avg_thr:>7.2f}"
            f"  {blk:>4} {trl:>4} {lg:>4}"
        )
    print()

    # ── Intrusion tracking: threat level × action ─────────────────────────────
    THREAT_NAMES = {0: "none", 1: "low", 2: "medium", 3: "high", 4: "critical"}
    OPTIMAL = {0: "log", 1: "log", 2: "troll", 3: "block", 4: "block"}

    print(f"  {DIV}")
    print("  Intrusion Tracking  —  Threat Level vs Defender Response")
    print(f"  {DIV}")
    print(
        f"  {'Threat':<20} {'N':>5}"
        f"  {'BLOCK':>6} {'TROLL':>6} {'LOG':>6}  Optimal"
    )
    print("  " + "─" * 60)
    for thr in range(5):
        if thr not in threat_actions:
            continue
        td = threat_actions[thr]
        total = sum(td.values())
        opt = OPTIMAL[thr]
        opt_cnt = td.get(opt, 0)
        label = f"{thr} ({THREAT_NAMES[thr]})"
        print(
            f"  {label:<20} {total:>5}"
            f"  {td.get('block',0):>6} {td.get('troll',0):>6} {td.get('log',0):>6}"
            f"  {opt.upper()} ({_pct(opt_cnt, total):.0f}%)"
        )
    print()

    # ── Top misclassification pairs ───────────────────────────────────────────
    mis_rows = [r for r in rows if _int(r, "correct_cls") == 0]
    if mis_rows:
        pairs: dict = defaultdict(int)
        for r in mis_rows:
            pairs[(r.get("true_cat", "?"), r.get("predicted_cat", "?"))] += 1

        print(f"  {DIV}")
        print(f"  Top Misclassifications  ({len(mis_rows)} errors, {_pct(len(mis_rows), n):.1f}%)")
        print(f"  {DIV}")
        for (tc, pc), cnt in sorted(pairs.items(), key=lambda x: -x[1])[:10]:
            print(f"  {tc:<16} → {pc:<16}  {cnt}×")
        print()

    print(f"{BAR}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="HoneyIQ pipeline run analyser",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", help="Path to a specific run CSV")
    group.add_argument(
        "--latest", action="store_true", help="Analyse the most recent run in data/"
    )
    args = parser.parse_args()

    if args.file:
        path = Path(args.file)
    else:
        path = find_latest(Path("data"))

    if not path.exists():
        print(f"[report] File not found: {path}", file=sys.stderr)
        sys.exit(1)

    rows = load_csv(path)
    report(rows, path)


if __name__ == "__main__":
    main()
