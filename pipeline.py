"""
HoneyIQ Pipeline Runner.

Tails the OpenCanary log file, extracts UNSW-NB15 features via the
honeyiq-attacker service, classifies the session and decides a response
via honeyiq-defender, then applies that response via honeypot-behavior-adjuster.

Data flow:
  OpenCanary log line
    → POST attacker /parse       → feature vector
    → POST defender /decide      → action (block | troll | log)
    → POST adjuster /adjust      → OpenCanary config updated + daemon reloaded

Usage:
  python pipeline.py [--log /var/log/opencanary.log] [--from-start]

  --log         Path to the OpenCanary JSON log file (default: /var/log/opencanary.log)
  --from-start  Process the entire log from the beginning instead of just new lines

Environment variables (override service URLs):
  ATTACKER_URL   default: http://localhost:8001
  DEFENDER_URL   default: http://localhost:8002
  ADJUSTER_URL   default: http://localhost:8003
"""
import argparse
import json
import os
import sys
import time

import requests

ATTACKER_URL = os.environ.get("ATTACKER_URL", "http://localhost:8001")
DEFENDER_URL = os.environ.get("DEFENDER_URL", "http://localhost:8002")
ADJUSTER_URL = os.environ.get("ADJUSTER_URL", "http://localhost:8003")

DEFAULT_LOG = "/var/log/opencanary.log"
POLL_INTERVAL = 0.5   # seconds between EOF re-checks
REQUEST_TIMEOUT = 10  # seconds per HTTP call


# ---------------------------------------------------------------------------
# Service health check
# ---------------------------------------------------------------------------

def wait_for_services(max_retries: int = 30, delay: float = 2.0):
    """Block until all three services are reachable."""
    urls = {
        "attacker": f"{ATTACKER_URL}/categories",
        "defender": f"{DEFENDER_URL}/health",
        "adjuster": f"{ADJUSTER_URL}/health",
    }
    for name, url in urls.items():
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(url, timeout=REQUEST_TIMEOUT)
                if r.status_code == 200:
                    print(f"[pipeline] {name} ready ({url})")
                    break
            except requests.RequestException:
                pass
            print(f"[pipeline] waiting for {name} ({attempt}/{max_retries})…")
            time.sleep(delay)
        else:
            print(f"[pipeline] ERROR: {name} not reachable after {max_retries} attempts")
            sys.exit(1)


# ---------------------------------------------------------------------------
# Per-event processing
# ---------------------------------------------------------------------------

def process_line(line: str) -> bool:
    """
    Parse one OpenCanary log line and drive it through the full pipeline.

    Returns True if the event was fully processed, False if it was skipped
    (blank line, parse failure, or service error).
    """
    line = line.strip()
    if not line:
        return False

    # --- parse JSON ---
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return False

    src_host = str(event.get("src_host", ""))
    logtype = int(event.get("logtype", 0))

    # --- extract features ---
    try:
        parse_resp = requests.post(
            f"{ATTACKER_URL}/parse",
            json={"event": event},
            timeout=REQUEST_TIMEOUT,
        )
        parse_resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[pipeline] attacker /parse error: {e}", file=sys.stderr)
        return False

    features = parse_resp.json()["features"]

    # --- classify + decide action ---
    try:
        decide_resp = requests.post(
            f"{DEFENDER_URL}/decide",
            json={"features": features},
            timeout=REQUEST_TIMEOUT,
        )
        decide_resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[pipeline] defender /decide error: {e}", file=sys.stderr)
        return False

    decision = decide_resp.json()
    action = decision["action"]
    attack_cat = decision.get("attack_cat", "?")
    threat_level = decision.get("threat_level", 0)
    confidence = decision.get("confidence", 0.0)

    print(
        f"[pipeline] src={src_host} logtype={logtype} "
        f"cat={attack_cat} threat={threat_level} "
        f"conf={confidence:.2f} → {action.upper()}"
    )

    # --- apply action ---
    try:
        adjust_resp = requests.post(
            f"{ADJUSTER_URL}/adjust",
            json={
                "action": action,
                "source_ip": src_host if src_host else None,
                "session_id": f"{src_host}:{logtype}",
                "reload": True,
            },
            timeout=REQUEST_TIMEOUT,
        )
        adjust_resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[pipeline] adjuster /adjust error: {e}", file=sys.stderr)
        return False

    return True


# ---------------------------------------------------------------------------
# Log tail loop
# ---------------------------------------------------------------------------

def tail_log(log_path: str, from_start: bool = False):
    """
    Open `log_path` and yield new lines as they are appended.
    If `from_start` is False (default), seek to EOF before watching.
    Handles log rotation by re-opening when the file shrinks.
    """
    print(f"[pipeline] watching {log_path}")
    position = 0

    while True:
        try:
            with open(log_path, "r") as fh:
                if not from_start and position == 0:
                    fh.seek(0, 2)   # seek to EOF on first open
                else:
                    fh.seek(position)

                while True:
                    line = fh.readline()
                    if line:
                        position = fh.tell()
                        yield line
                    else:
                        # Check for log rotation (file shrank)
                        try:
                            if os.path.getsize(log_path) < position:
                                print("[pipeline] log rotated, re-opening")
                                position = 0
                                break
                        except OSError:
                            pass
                        time.sleep(POLL_INTERVAL)

        except FileNotFoundError:
            print(f"[pipeline] waiting for {log_path} to appear…")
            time.sleep(2)
            position = 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="HoneyIQ pipeline runner")
    parser.add_argument(
        "--log",
        default=os.environ.get("OPENCANARY_LOG", DEFAULT_LOG),
        help=f"Path to OpenCanary log file (default: {DEFAULT_LOG})",
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="Process the full log from the beginning instead of tailing",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Skip the service health-check on startup",
    )
    args = parser.parse_args()

    if not args.no_wait:
        wait_for_services()

    processed = 0
    skipped = 0
    for line in tail_log(args.log, from_start=args.from_start):
        if process_line(line):
            processed += 1
        else:
            skipped += 1
        if (processed + skipped) % 100 == 0 and (processed + skipped) > 0:
            print(f"[pipeline] stats: processed={processed} skipped={skipped}")


if __name__ == "__main__":
    main()
