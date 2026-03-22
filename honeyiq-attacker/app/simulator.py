"""
Attack simulator: generates synthetic labeled session data aligned to
UNSW-NB15 feature schema. Produces a pandas DataFrame suitable for
classifier training.
"""
import numpy as np
import pandas as pd
from typing import Optional
from .features import (
    SessionFeatures,
    FEATURE_NAMES,
    ATTACK_CATEGORIES,
    CATEGORY_TO_IDX,
    NUM_FEATURES,
)

RNG = np.random.default_rng(42)


def _normal_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.01, 0.4),
        proto=rng.choice([6, 17]),  # TCP=6, UDP=17
        service=rng.integers(0, 5),
        state=1,
        spkts=rng.integers(1, 3),
        dpkts=rng.integers(1, 3),
        sbytes=rng.integers(40, 200),
        dbytes=rng.integers(40, 200),
        rate=rng.uniform(10, 200),
        sttl=64,
        dttl=64,
        sload=rng.uniform(100, 2000),
        dload=rng.uniform(100, 2000),
        sinpkt=rng.uniform(0.1, 5.0),
        dinpkt=rng.uniform(0.1, 5.0),
        sjit=rng.uniform(0, 2),
        djit=rng.uniform(0, 2),
        smean=rng.uniform(60, 100),
        dmean=rng.uniform(60, 100),
    )


def _dos_session(rng: np.random.Generator) -> SessionFeatures:
    spkts = rng.integers(500, 2000)
    return SessionFeatures(
        dur=rng.uniform(1, 10),
        proto=rng.choice([6, 17, 1]),  # 1=ICMP
        service=0,
        state=2,
        spkts=spkts,
        dpkts=rng.integers(0, 10),
        sbytes=spkts * rng.integers(40, 100),
        dbytes=rng.integers(0, 500),
        rate=rng.uniform(5000, 50000),
        sttl=rng.integers(30, 64),
        dttl=rng.integers(30, 64),
        sload=rng.uniform(50000, 500000),
        dload=rng.uniform(0, 1000),
        sloss=rng.integers(50, 300),
        dloss=rng.integers(0, 10),
        sinpkt=rng.uniform(0.001, 0.1),
        smean=rng.uniform(40, 80),
        dmean=0.0,
        ct_src_ltm=rng.integers(80, 100),
        ct_srv_src=rng.integers(50, 100),
    )


def _recon_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.001, 0.05),
        proto=6,
        service=rng.integers(0, 10),
        state=rng.choice([0, 1, 3]),
        spkts=rng.integers(20, 80),
        dpkts=rng.integers(0, 5),
        sbytes=rng.integers(100, 500),
        dbytes=rng.integers(0, 100),
        rate=rng.uniform(200, 2000),
        sttl=rng.integers(50, 128),
        smean=rng.uniform(20, 80),
        dmean=rng.uniform(0, 30),
        ct_dst_ltm=rng.integers(50, 100),
        ct_src_ltm=rng.integers(40, 100),
        ct_srv_src=rng.integers(20, 80),
        sinpkt=rng.uniform(0.1, 2.0),
    )


def _exploit_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.5, 30),
        proto=6,
        service=1,  # HTTP
        state=1,
        spkts=rng.integers(10, 100),
        dpkts=rng.integers(10, 100),
        sbytes=rng.integers(500, 5000),
        dbytes=rng.integers(500, 10000),
        rate=rng.uniform(500, 5000),
        sttl=64,
        dttl=64,
        sload=rng.uniform(1000, 20000),
        dload=rng.uniform(1000, 20000),
        trans_depth=rng.integers(3, 10),
        response_body_len=rng.integers(1000, 50000),
        smean=rng.uniform(80, 400),
        dmean=rng.uniform(100, 500),
        stcpb=int(rng.integers(1000000, 4000000000)),
        dtcpb=int(rng.integers(1000000, 4000000000)),
        tcprtt=rng.uniform(0.001, 0.05),
        synack=rng.uniform(0.001, 0.02),
        ackdat=rng.uniform(0.001, 0.02),
    )


def _shellcode_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.1, 5),
        proto=6,
        service=rng.integers(0, 3),
        state=1,
        spkts=rng.integers(5, 30),
        dpkts=rng.integers(5, 30),
        sbytes=rng.integers(100, 800),
        dbytes=rng.integers(100, 600),
        rate=rng.uniform(200, 3000),
        sttl=rng.integers(32, 128),
        dttl=rng.integers(32, 128),
        smean=rng.uniform(60, 250),
        dmean=rng.uniform(60, 200),
        stcpb=int(rng.integers(1000000, 4000000000)),
        dtcpb=int(rng.integers(1000000, 4000000000)),
        sloss=rng.integers(0, 5),
        dloss=rng.integers(0, 5),
    )


def _backdoor_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(60, 600),
        proto=6,
        service=rng.integers(2, 6),
        state=1,
        spkts=rng.integers(50, 500),
        dpkts=rng.integers(50, 500),
        sbytes=rng.integers(500, 50000),
        dbytes=rng.integers(500, 50000),
        rate=rng.uniform(100, 2000),
        sttl=64,
        dttl=64,
        sload=rng.uniform(500, 10000),
        dload=rng.uniform(500, 10000),
        sloss=0,
        dloss=0,
        smean=rng.uniform(200, 800),
        dmean=rng.uniform(200, 800),
        swin=rng.integers(8192, 65535),
        dwin=rng.integers(8192, 65535),
        tcprtt=rng.uniform(0.01, 0.1),
    )


def _worm_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.5, 5),
        proto=6,
        service=rng.integers(0, 5),
        state=rng.choice([0, 1]),
        spkts=rng.integers(10, 60),
        dpkts=rng.integers(10, 60),
        sbytes=rng.integers(200, 2000),
        dbytes=rng.integers(200, 2000),
        rate=rng.uniform(1000, 10000),
        sttl=rng.integers(32, 64),
        dttl=rng.integers(32, 64),
        ct_src_ltm=rng.integers(30, 100),
        ct_dst_ltm=rng.integers(30, 100),
        ct_dst_src_ltm=rng.integers(20, 80),
        is_sm_ips_ports=1,
        smean=rng.uniform(100, 400),
        dmean=rng.uniform(100, 400),
    )


def _fuzzer_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.1, 20),
        proto=rng.choice([6, 17]),
        service=rng.integers(0, 8),
        state=rng.choice([0, 1, 2, 3]),
        spkts=rng.integers(20, 200),
        dpkts=rng.integers(20, 200),
        sbytes=rng.integers(200, 5000),
        dbytes=rng.integers(200, 5000),
        rate=rng.uniform(500, 8000),
        sjit=rng.uniform(50, 200),
        djit=rng.uniform(50, 200),
        sinpkt=rng.uniform(10, 100),
        dinpkt=rng.uniform(10, 100),
        smean=rng.uniform(50, 300),
        dmean=rng.uniform(50, 300),
    )


def _analysis_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.5, 30),
        proto=6,
        service=1,  # HTTP
        state=1,
        spkts=rng.integers(15, 100),
        dpkts=rng.integers(15, 100),
        sbytes=rng.integers(500, 8000),
        dbytes=rng.integers(500, 8000),
        rate=rng.uniform(300, 4000),
        ct_flw_http_mthd=rng.integers(6, 30),
        trans_depth=rng.integers(1, 5),
        response_body_len=rng.integers(100, 5000),
        smean=rng.uniform(100, 500),
        dmean=rng.uniform(100, 500),
    )


def _generic_session(rng: np.random.Generator) -> SessionFeatures:
    return SessionFeatures(
        dur=rng.uniform(0.1, 10),
        proto=rng.integers(0, 20),
        service=rng.integers(0, 10),
        state=rng.integers(0, 5),
        spkts=rng.integers(5, 100),
        dpkts=rng.integers(5, 100),
        sbytes=rng.integers(100, 3000),
        dbytes=rng.integers(100, 3000),
        rate=rng.uniform(100, 3000),
        smean=rng.uniform(50, 300),
        dmean=rng.uniform(50, 300),
    )


_GENERATORS = {
    "Normal": _normal_session,
    "DoS": _dos_session,
    "Reconnaissance": _recon_session,
    "Exploits": _exploit_session,
    "Shellcode": _shellcode_session,
    "Backdoors": _backdoor_session,
    "Worms": _worm_session,
    "Fuzzers": _fuzzer_session,
    "Analysis": _analysis_session,
    "Generic": _generic_session,
}


def generate_sessions(
    n_samples: int = 10000,
    class_weights: Optional[dict] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate n_samples synthetic attack/normal sessions.

    Returns a DataFrame with FEATURE_NAMES columns plus 'label' (int)
    and 'attack_cat' (str).
    """
    rng = np.random.default_rng(seed)

    if class_weights is None:
        # Realistic imbalanced distribution (Normal majority)
        class_weights = {
            "Normal": 0.35,
            "Generic": 0.18,
            "Exploits": 0.15,
            "Fuzzers": 0.09,
            "Reconnaissance": 0.07,
            "DoS": 0.05,
            "Analysis": 0.04,
            "Backdoors": 0.03,
            "Shellcode": 0.02,
            "Worms": 0.02,
        }

    cats = list(class_weights.keys())
    probs = np.array([class_weights[c] for c in cats])
    probs /= probs.sum()

    chosen_cats = rng.choice(cats, size=n_samples, p=probs)

    rows = []
    for cat in chosen_cats:
        features = _GENERATORS[cat](rng)
        row = {name: val for name, val in zip(FEATURE_NAMES, features.to_array())}
        row["attack_cat"] = cat
        row["label"] = CATEGORY_TO_IDX[cat]
        rows.append(row)

    df = pd.DataFrame(rows)
    return df
