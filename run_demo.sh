#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# HoneyIQ Demo Runner
#
# Runs the full end-to-end pipeline locally (no Docker required):
#   1. Install Python dependencies for all three services
#   2. Generate synthetic training data (50 000 sessions)
#   3. Train the threat classifier + RL agent
#   4. Start all three microservices in the background
#   5. Run the simulation pipeline
#   6. Print the analysis report
#   7. Shut down the services on exit
#
# Usage:
#   ./run_demo.sh [options]
#
# Options:
#   --sessions N     Attack sessions to simulate (default: 200)
#   --dry-run        Skip adjuster /adjust calls
#   --no-train       Skip data generation + model training (reuse existing)
#   --no-install     Skip pip install steps
#   --samples N      Synthetic training samples to generate (default: 50000)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Defaults ─────────────────────────────────────────────────────────────────
SESSIONS=200
DRY_RUN=0
SKIP_TRAIN=0
SKIP_INSTALL=0
TRAIN_SAMPLES=50000

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sessions)    SESSIONS="$2";      shift 2 ;;
    --samples)     TRAIN_SAMPLES="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=1;          shift   ;;
    --no-train)    SKIP_TRAIN=1;       shift   ;;
    --no-install)  SKIP_INSTALL=1;     shift   ;;
    -h|--help)
      sed -n '2,/^# ─\+$/p' "$0" | grep '^#' | sed 's/^# \?//'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATTACKER_DIR="$ROOT/honeyiq-attacker"
DEFENDER_DIR="$ROOT/honeyiq-defender"
ADJUSTER_DIR="$ROOT/honeypot-behavior-adjuster"

ATTACKER_LOG=/tmp/honeyiq-attacker.log
DEFENDER_LOG=/tmp/honeyiq-defender.log
ADJUSTER_LOG=/tmp/honeyiq-adjuster.log

# ── Service PIDs (populated later) ───────────────────────────────────────────
PIDS=()

cleanup() {
  echo ""
  echo "[demo] Stopping services (PIDs: ${PIDS[*]:-none})..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  echo "[demo] Services stopped."
}
trap cleanup EXIT INT TERM

# ── Helpers ───────────────────────────────────────────────────────────────────
step()  { echo ""; echo "══════════════════════════════════════════════════"; echo "  $*"; echo "══════════════════════════════════════════════════"; }
info()  { echo "[demo] $*"; }
warn()  { echo "[demo] WARNING: $*" >&2; }

# Wait until an HTTP endpoint returns 200, or fail after N retries
wait_http() {
  local name="$1" url="$2" retries="${3:-30}" delay="${4:-2}"
  for i in $(seq 1 "$retries"); do
    if curl -sf "$url" -o /dev/null 2>/dev/null; then
      info "$name ready  ($url)"
      return 0
    fi
    info "$name not ready yet ($i/$retries) — retrying in ${delay}s"
    sleep "$delay"
  done
  echo "[demo] ERROR: $name did not become ready after $retries attempts." >&2
  echo "       Check logs: $ATTACKER_LOG  $DEFENDER_LOG  $ADJUSTER_LOG" >&2
  exit 1
}

# ── 1. Install dependencies ───────────────────────────────────────────────────
if [[ $SKIP_INSTALL -eq 0 ]]; then
  step "Installing Python dependencies"
  pip install -q -r "$ATTACKER_DIR/requirements.txt"
  pip install -q -r "$DEFENDER_DIR/requirements.txt"
  pip install -q -r "$ADJUSTER_DIR/requirements.txt"
  # pipeline scripts only need requests (already pulled in above)
  info "Dependencies installed."
fi

# ── 2. Generate training data ─────────────────────────────────────────────────
if [[ $SKIP_TRAIN -eq 0 ]]; then
  step "Generating $TRAIN_SAMPLES synthetic attack sessions"
  mkdir -p "$ATTACKER_DIR/data"
  (cd "$ATTACKER_DIR" && python train.py \
      --samples "$TRAIN_SAMPLES" \
      --out data/sessions.csv)
fi

# ── 3. Train models ───────────────────────────────────────────────────────────
if [[ $SKIP_TRAIN -eq 0 ]]; then
  step "Training threat classifier (5-fold CV + D3QN RL agent)"
  mkdir -p "$DEFENDER_DIR/models"
  (cd "$DEFENDER_DIR" && python train.py \
      --data "$ATTACKER_DIR/data/sessions.csv" \
      --epochs 30 \
      --rl-episodes 1000)
fi

# Sanity-check: models must exist before starting the defender
if [[ ! -f "$DEFENDER_DIR/models/classifier.pt" ]]; then
  warn "models/classifier.pt not found — run without --no-train, or train manually."
fi

# ── 3b. Evaluate models (MCC, Kappa, threat-level accuracy, RL regret) ────────
if [[ $SKIP_TRAIN -eq 0 ]]; then
  step "Model evaluation  (MCC · Cohen's Kappa · threat-level accuracy · RL regret)"
  (cd "$DEFENDER_DIR" && python evaluate.py \
      --data "$ATTACKER_DIR/data/sessions.csv" \
      --n-eval 1000)
fi

# ── 4. Start microservices ────────────────────────────────────────────────────
step "Starting microservices"

info "attacker  :8001  (log → $ATTACKER_LOG)"
(cd "$ATTACKER_DIR" && uvicorn app.main:app \
    --host 127.0.0.1 --port 8001 \
    --log-level warning) >"$ATTACKER_LOG" 2>&1 &
PIDS+=($!)

info "defender  :8002  (log → $DEFENDER_LOG)"
(cd "$DEFENDER_DIR" && uvicorn app.main:app \
    --host 127.0.0.1 --port 8002 \
    --log-level warning) >"$DEFENDER_LOG" 2>&1 &
PIDS+=($!)

info "adjuster  :8003  (log → $ADJUSTER_LOG)"
(cd "$ADJUSTER_DIR" && uvicorn app.main:app \
    --host 127.0.0.1 --port 8003 \
    --log-level warning) >"$ADJUSTER_LOG" 2>&1 &
PIDS+=($!)

# Wait for all three to be healthy
wait_http "attacker" "http://127.0.0.1:8001/categories"
wait_http "defender" "http://127.0.0.1:8002/health"
wait_http "adjuster" "http://127.0.0.1:8003/health"

# ── 5. Run simulation ─────────────────────────────────────────────────────────
step "Simulating $SESSIONS attack sessions"
mkdir -p "$ROOT/data"

SIM_ARGS=(--sessions "$SESSIONS" --no-wait)
[[ $DRY_RUN -eq 1 ]] && SIM_ARGS+=(--dry-run)

(cd "$ROOT" && python simulate_pipeline.py "${SIM_ARGS[@]}")

# ── 6. Print analysis report ──────────────────────────────────────────────────
step "Pipeline report"
(cd "$ROOT" && python report.py --latest)

info "Service logs:"
info "  attacker → $ATTACKER_LOG"
info "  defender → $DEFENDER_LOG"
info "  adjuster → $ADJUSTER_LOG"
