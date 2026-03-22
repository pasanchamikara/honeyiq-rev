# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

HoneyIQ is an adaptive honeypot system that classifies attacker intent and adjusts the honeypot environment in real time. It predicts threat escalation (using UNSW-NB15 / KDD-NB15 attack categories as labels) and responds by blocking, trolling, or silently logging sessions via a reinforcement learning agent.

## Services

The system is three microservices:

| Service | Role |
|---|---|
| `honeyiq-attacker` | Simulates attacker behavior; generates labeled training data for the classifier |
| `honeyiq-defender` | Classifies sessions and runs the RL agent (Gymnasium environment) that decides responses |
| `honeypot-behavior-adjuster` | FastAPI service + shell script that rewrites OpenCanary config and reloads the daemon |

Inter-service communication: prefer REST (FastAPI) for simple calls; use gRPC when latency or payload size makes HTTP inefficient.

## Tech Stack

- **Python** — all services
- **PyTorch** — RL policy network and threat classifier
- **scikit-learn** — preprocessing, baseline classifiers, evaluation metrics
- **OpenAI Gymnasium** — RL environment wrapping honeypot state
- **Pandas / NumPy** — feature engineering and data pipelines
- **FastAPI** — HTTP APIs for each service
- **OpenCanary** — the actual honeypot daemon being controlled
- **Pickle / joblib** — model serialization for reuse across services

## Common Commands

These commands will apply once the services are scaffolded. Run them from the relevant service directory.

```bash
# Install dependencies (per service)
pip install -r requirements.txt

# Run a service
uvicorn app.main:app --reload --port <PORT>

# Train classifier or RL agent
python train.py

# Evaluate a saved model
python evaluate.py --model models/classifier.pkl

# Run tests
pytest tests/ -v

# Run a single test
pytest tests/test_classifier.py::test_threat_classification -v

# Reload OpenCanary after config change (honeypot-behavior-adjuster)
./scripts/reload_opencanary.sh
```

## Architecture Notes

### Threat Classification (`honeyiq-defender`)
- Input features are derived from live session telemetry, aligned to UNSW-NB15 feature schema.
- Labels map to cyber kill chain stages: Reconnaissance → Exploitation → Lateral Movement → Exfiltration.
- Trained model is exported to `models/classifier.pkl` (joblib) and loaded at service startup.

### RL Environment (`honeyiq-defender`)
- Gymnasium `Env` subclass where **state** = current session feature vector, **action space** = {block, troll, log}, **reward** = function of threat level change after action.
- Policy network trained with PPO or DQN (PyTorch); persisted to `models/rl_policy.pt`.

### Honeypot Adjuster (`honeypot-behavior-adjuster`)
- FastAPI endpoint receives action decisions from the defender.
- A Python writer updates `/etc/opencanary.conf` (or equivalent), then calls `reload_opencanary.sh` via `subprocess`.
- OpenCanary must run as a service that can be reloaded without full restart where possible.

### Data Flow
```
OpenCanary logs → honeyiq-attacker (feature extraction + labeling)
                → honeyiq-defender (classify + RL decision)
                → honeypot-behavior-adjuster (reconfigure OpenCanary)
```

## Model Persistence Convention

- scikit-learn / preprocessing: `joblib.dump` → `models/*.pkl`
- PyTorch networks: `torch.save(state_dict)` → `models/*.pt`
- Each service loads its model at startup; retrain scripts overwrite the same paths.
