"""
Assigns UNSW-NB15 attack category labels to simulated sessions based on
behavioral characteristics of the feature vector.
"""
import numpy as np
from .features import SessionFeatures, ATTACK_CATEGORIES, CATEGORY_TO_IDX


def label_session(features: SessionFeatures, attack_category: str) -> int:
    """Return the integer label for a given attack category string."""
    return CATEGORY_TO_IDX[attack_category]


def infer_label_from_features(features: SessionFeatures) -> str:
    """
    Heuristically infer an attack category from feature values.
    Used to validate simulator output and for unit tests.
    """
    f = features

    # Normal: very low packet counts, short duration
    if f.spkts <= 2 and f.dpkts <= 2 and f.dur < 0.5:
        return "Normal"

    # DoS: high packet rate, many source packets, low unique services
    if f.rate > 5000 and f.spkts > 500 and f.sloss > 50:
        return "DoS"

    # Reconnaissance: many destination connections, low bytes per packet
    if f.ct_dst_ltm > 50 and f.smean < 100 and f.spkts > 20:
        return "Reconnaissance"

    # Exploits: medium duration, notable payload size, TCP-based
    if f.response_body_len > 1000 and f.trans_depth > 2 and f.proto == 6:
        return "Exploits"

    # Shellcode: small payload but suspicious sequence numbers
    if 50 < f.smean < 300 and f.stcpb != 0 and f.dtcpb != 0 and f.sbytes < 1000:
        return "Shellcode"

    # Backdoors: long duration, bidirectional bytes, low packet loss
    if f.dur > 60 and f.sbytes > 500 and f.dbytes > 500 and f.sloss == 0:
        return "Backdoors"

    # Worms: many source+destination connections, self-propagating pattern
    if f.ct_src_ltm > 30 and f.ct_dst_ltm > 30 and f.is_sm_ips_ports == 1:
        return "Worms"

    # Fuzzers: high jitter, irregular inter-packet times
    if f.sjit > 50 and f.djit > 50 and f.sinpkt > 10:
        return "Fuzzers"

    # Analysis: moderate traffic with many HTTP methods
    if f.ct_flw_http_mthd > 5 and f.service == 1:
        return "Analysis"

    # Generic: catch-all for traffic that doesn't fit other patterns
    return "Generic"
