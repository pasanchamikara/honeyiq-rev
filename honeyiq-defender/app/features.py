"""
Re-exports the UNSW-NB15 feature schema from honeyiq-attacker.
In production these would be shared via a package; here we keep them
in sync by duplicating the canonical definitions.
"""
from dataclasses import dataclass, asdict
import numpy as np

FEATURE_NAMES = [
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt",
    "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt",
    "synack", "ackdat", "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
]

NUM_FEATURES = len(FEATURE_NAMES)

ATTACK_CATEGORIES = [
    "Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms",
]
NUM_CLASSES = len(ATTACK_CATEGORIES)
CATEGORY_TO_IDX = {c: i for i, c in enumerate(ATTACK_CATEGORIES)}
IDX_TO_CATEGORY = {i: c for i, c in enumerate(ATTACK_CATEGORIES)}

THREAT_LEVEL = {
    "Normal": 0, "Reconnaissance": 1, "Fuzzers": 2, "Analysis": 1,
    "Generic": 2, "Exploits": 3, "Shellcode": 3, "Backdoors": 4,
    "Worms": 4, "DoS": 3,
}

# RL action space
ACTIONS = {0: "block", 1: "troll", 2: "log"}
NUM_ACTIONS = len(ACTIONS)
