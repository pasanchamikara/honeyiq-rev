"""
honeyiq-defender FastAPI service.

Endpoints:
  POST /classify    - Classify a session feature vector
  POST /decide      - Classify + RL action decision
  GET  /health      - Liveness check
"""
import os
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from .features import FEATURE_NAMES, NUM_FEATURES, ACTIONS, THREAT_LEVEL, IDX_TO_CATEGORY
from .classifier import ThreatClassifier
from .rl_agent import DQNAgent

app = FastAPI(title="HoneyIQ Defender", version="0.1.0")

# Loaded at startup
_classifier = ThreatClassifier()
_agent = DQNAgent()

CLASSIFIER_MODEL = os.environ.get("CLASSIFIER_MODEL", "models/classifier.pt")
CLASSIFIER_SCALER = os.environ.get("CLASSIFIER_SCALER", "models/scaler.pkl")
RL_POLICY = os.environ.get("RL_POLICY", "models/rl_policy.pt")


@app.on_event("startup")
def load_models():
    if os.path.exists(CLASSIFIER_MODEL) and os.path.exists(CLASSIFIER_SCALER):
        _classifier.load(CLASSIFIER_MODEL, CLASSIFIER_SCALER)
        print("[defender] Classifier loaded.")
    else:
        print("[defender] WARNING: Classifier model not found. Run train.py first.")

    if os.path.exists(RL_POLICY):
        _agent.load(RL_POLICY)
        print("[defender] RL policy loaded.")
    else:
        print("[defender] WARNING: RL policy not found. Run train.py first.")


class SessionRequest(BaseModel):
    features: dict  # {feature_name: value, ...}


class ClassifyResponse(BaseModel):
    attack_cat: str
    label: int
    threat_level: int
    confidence: float
    probabilities: dict


class DecideResponse(BaseModel):
    attack_cat: str
    label: int
    threat_level: int
    confidence: float
    action: str
    action_id: int


def _dict_to_array(features: dict) -> np.ndarray:
    vec = np.zeros(NUM_FEATURES, dtype=np.float32)
    for i, name in enumerate(FEATURE_NAMES):
        vec[i] = float(features.get(name, 0.0))
    return vec


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: SessionRequest):
    if _classifier.model is None:
        raise HTTPException(503, "Classifier not loaded")
    vec = _dict_to_array(req.features)
    result = _classifier.predict_single(vec)
    return ClassifyResponse(**result)


@app.post("/decide", response_model=DecideResponse)
def decide(req: SessionRequest):
    if _classifier.model is None:
        raise HTTPException(503, "Classifier not loaded")

    vec = _dict_to_array(req.features)
    cls_result = _classifier.predict_single(vec)

    action_id = _agent.greedy_action(vec)
    action_name = ACTIONS[action_id]

    return DecideResponse(
        attack_cat=cls_result["attack_cat"],
        label=cls_result["label"],
        threat_level=cls_result["threat_level"],
        confidence=cls_result["confidence"],
        action=action_name,
        action_id=action_id,
    )


@app.get("/health")
def health():
    return {
        "classifier_loaded": _classifier.model is not None,
        "rl_loaded": _agent.policy_net is not None,
    }
