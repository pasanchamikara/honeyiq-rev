"""
UNSW-NB15 aligned feature schema for attack sessions.
A subset of the 49 UNSW-NB15 features relevant to session-level analysis.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np

# Feature names in canonical order (used for numpy arrays / DataFrames)
FEATURE_NAMES = [
    "dur",          # Duration of the record
    "proto",        # Transaction protocol (encoded)
    "service",      # Service (encoded)
    "state",        # Connection state (encoded)
    "spkts",        # Source-to-destination packet count
    "dpkts",        # Destination-to-source packet count
    "sbytes",       # Source-to-destination bytes
    "dbytes",       # Destination-to-source bytes
    "rate",         # Transfer rate (bytes/sec)
    "sttl",         # Source-to-destination time-to-live
    "dttl",         # Destination-to-source time-to-live
    "sload",        # Source bits per second
    "dload",        # Destination bits per second
    "sloss",        # Source packets retransmitted / dropped
    "dloss",        # Destination packets retransmitted / dropped
    "sinpkt",       # Source inter-packet arrival time (ms)
    "dinpkt",       # Destination inter-packet arrival time (ms)
    "sjit",         # Source jitter (ms)
    "djit",         # Destination jitter (ms)
    "swin",         # Source TCP window size
    "stcpb",        # Source TCP base sequence number
    "dtcpb",        # Destination TCP base sequence number
    "dwin",         # Destination TCP window size
    "tcprtt",       # TCP connection setup round-trip time
    "synack",       # TCP connection setup time (syn→syn_ack)
    "ackdat",       # TCP connection setup time (syn_ack→ack)
    "smean",        # Mean of flow packet size transmitted by src
    "dmean",        # Mean of flow packet size transmitted by dst
    "trans_depth",  # Number of concurrent HTTP/FTP commands
    "response_body_len",  # Actual uncompressed content size
    "ct_srv_src",   # # connections with same service+src in last 100
    "ct_state_ttl", # # connections with same state and TTL in last 100
    "ct_dst_ltm",   # # connections to same dst in last 100
    "ct_src_dport_ltm",  # # connections from same src+dst port in last 100
    "ct_dst_sport_ltm",  # # connections to same dst+src port in last 100
    "ct_dst_src_ltm",    # # connections to same dst+src in last 100
    "is_ftp_login",      # If FTP session has login
    "ct_ftp_cmd",        # # FTP commands in an FTP session
    "ct_flw_http_mthd",  # # HTTP flows with the same method
    "ct_src_ltm",        # # connections from same src in last 100
    "ct_srv_dst",        # # connections with same service+dst in last 100
    "is_sm_ips_ports",   # If src/dst IP+port matches within 100 connections
]

NUM_FEATURES = len(FEATURE_NAMES)

# Attack categories from UNSW-NB15
ATTACK_CATEGORIES = [
    "Normal",
    "Fuzzers",
    "Analysis",
    "Backdoors",
    "DoS",
    "Exploits",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms",
]

NUM_CLASSES = len(ATTACK_CATEGORIES)
CATEGORY_TO_IDX = {cat: i for i, cat in enumerate(ATTACK_CATEGORIES)}
IDX_TO_CATEGORY = {i: cat for i, cat in enumerate(ATTACK_CATEGORIES)}

# Cyber kill chain stage mapping
KILL_CHAIN_STAGE = {
    "Normal": "none",
    "Reconnaissance": "reconnaissance",
    "Fuzzers": "weaponization",
    "Analysis": "weaponization",
    "Generic": "delivery",
    "Exploits": "exploitation",
    "Shellcode": "exploitation",
    "Backdoors": "installation",
    "Worms": "command_and_control",
    "DoS": "actions_on_objectives",
}

# Threat level (0=none, 1=low, 2=medium, 3=high, 4=critical)
THREAT_LEVEL = {
    "Normal": 0,
    "Reconnaissance": 1,
    "Fuzzers": 2,
    "Analysis": 1,
    "Generic": 2,
    "Exploits": 3,
    "Shellcode": 3,
    "Backdoors": 4,
    "Worms": 4,
    "DoS": 3,
}


@dataclass
class SessionFeatures:
    dur: float = 0.0
    proto: int = 0
    service: int = 0
    state: int = 0
    spkts: int = 0
    dpkts: int = 0
    sbytes: int = 0
    dbytes: int = 0
    rate: float = 0.0
    sttl: int = 64
    dttl: int = 64
    sload: float = 0.0
    dload: float = 0.0
    sloss: int = 0
    dloss: int = 0
    sinpkt: float = 0.0
    dinpkt: float = 0.0
    sjit: float = 0.0
    djit: float = 0.0
    swin: int = 0
    stcpb: int = 0
    dtcpb: int = 0
    dwin: int = 0
    tcprtt: float = 0.0
    synack: float = 0.0
    ackdat: float = 0.0
    smean: float = 0.0
    dmean: float = 0.0
    trans_depth: int = 0
    response_body_len: int = 0
    ct_srv_src: int = 0
    ct_state_ttl: int = 0
    ct_dst_ltm: int = 0
    ct_src_dport_ltm: int = 0
    ct_dst_sport_ltm: int = 0
    ct_dst_src_ltm: int = 0
    is_ftp_login: int = 0
    ct_ftp_cmd: int = 0
    ct_flw_http_mthd: int = 0
    ct_src_ltm: int = 0
    ct_srv_dst: int = 0
    is_sm_ips_ports: int = 0

    def to_array(self) -> np.ndarray:
        return np.array(list(asdict(self).values()), dtype=np.float32)
