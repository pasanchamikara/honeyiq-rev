"""
honeyiq-attacker FastAPI service.

Endpoints:
  POST /generate   - Generate synthetic labeled sessions
  GET  /sample     - Return a single simulated session with its label
"""
from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import Optional, Any
import pandas as pd

from .simulator import generate_sessions
from .features import ATTACK_CATEGORIES, CATEGORY_TO_IDX, IDX_TO_CATEGORY
from .log_parser import parse_log_event, SessionTracker

app = FastAPI(title="HoneyIQ Attacker", version="0.1.0")


class GenerateRequest(BaseModel):
    n_samples: int = 1000
    seed: int = 42


class GenerateResponse(BaseModel):
    n_generated: int
    class_distribution: dict


class SampleResponse(BaseModel):
    features: dict
    attack_cat: str
    label: int
    threat_level: int


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    """Generate synthetic sessions and persist to data/sessions.csv."""
    df = generate_sessions(n_samples=req.n_samples, seed=req.seed)
    df.to_csv("data/sessions.csv", index=False)
    dist = df["attack_cat"].value_counts().to_dict()
    return GenerateResponse(n_generated=len(df), class_distribution=dist)


@app.get("/sample", response_model=SampleResponse)
def sample(
    attack_cat: Optional[str] = Query(None, description="Force a specific category"),
    seed: Optional[int] = Query(None),
):
    """Return a single simulated session."""
    import random
    _seed = seed if seed is not None else random.randint(0, 999999)
    n = 10  # generate small batch, pick first matching
    df = generate_sessions(n_samples=n, seed=_seed)

    if attack_cat:
        row = df[df["attack_cat"] == attack_cat]
        if row.empty:
            df2 = generate_sessions(n_samples=100, seed=_seed + 1)
            row = df2[df2["attack_cat"] == attack_cat]
        if not row.empty:
            row = row.iloc[0]
        else:
            row = df.iloc[0]
    else:
        row = df.iloc[0]

    from .features import THREAT_LEVEL, FEATURE_NAMES
    features = {name: float(row[name]) for name in FEATURE_NAMES}
    cat = str(row["attack_cat"])
    return SampleResponse(
        features=features,
        attack_cat=cat,
        label=int(CATEGORY_TO_IDX[cat]),
        threat_level=THREAT_LEVEL[cat],
    )


@app.get("/categories")
def categories():
    return {"categories": ATTACK_CATEGORIES, "label_map": CATEGORY_TO_IDX}


class ParseRequest(BaseModel):
    """A raw OpenCanary log event (already decoded from JSON)."""
    event: dict


class ParseResponse(BaseModel):
    features: dict
    src_host: str
    dst_host: str
    dst_port: int
    logtype: int


# Per-service session tracker keeps rolling ct_* state across requests
_parse_tracker = SessionTracker()


@app.post("/parse", response_model=ParseResponse)
def parse(req: ParseRequest):
    """
    Convert a single OpenCanary log event dict to a UNSW-NB15 feature vector.

    The caller should POST the raw JSON object from one line of the OpenCanary
    log file.  The service maintains a rolling window of recent events to
    compute context-count (ct_*) features across calls.
    """
    result = parse_log_event(req.event, tracker=_parse_tracker)
    from .features import FEATURE_NAMES
    return ParseResponse(
        features=dict(zip(FEATURE_NAMES, result.to_array().tolist())),
        src_host=str(req.event.get("src_host", "")),
        dst_host=str(req.event.get("dst_host", "")),
        dst_port=int(req.event.get("dst_port", 0)),
        logtype=int(req.event.get("logtype", 0)),
    )
