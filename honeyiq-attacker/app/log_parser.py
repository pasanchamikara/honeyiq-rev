"""
OpenCanary log parser.

Reads JSON log events emitted by OpenCanary and maps them to UNSW-NB15
aligned feature vectors consumable by honeyiq-defender.

OpenCanary event schema (per line in the log file):
  {
    "dst_host": "192.168.1.1", "dst_port": 22,
    "src_host": "10.0.0.1",   "src_port": 54321,
    "logtype": 4000,
    "logdata": {"USERNAME": "root", "PASSWORD": "admin"},
    "local_time": "2024-01-01 12:00:00.000000",
    "utc_time":   "2024-01-01 12:00:00.000000",
    "node_id": "opencanary-1"
  }

logtype reference:
  1000 = portscan
  2000 = FTP login attempt
  3000 = HTTP login attempt
  4000 = SSH login attempt
  5000 = Telnet login attempt
  6000 = HTTP request (no credentials)
  8000 = SMB file/connection access
  9000 = MySQL login attempt
 10001 = TFTP request
 11000 = NTP monlist (amplification recon)
 13000 = VNC connection
"""
import json
import time
from collections import deque
from typing import Optional

from .features import SessionFeatures, FEATURE_NAMES

# ---------------------------------------------------------------------------
# Encoding maps (must stay consistent with simulator.py)
# ---------------------------------------------------------------------------

PROTO_ENC = {"tcp": 1, "udp": 2, "icmp": 3, "other": 0}

SERVICE_ENC = {
    "-": 0, "ftp": 1, "ftp-data": 2, "http": 3, "irc": 4,
    "pop3": 5, "smtp": 6, "snmp": 7, "ssh": 8, "dns": 9,
    "dhcp": 10, "ssl": 11, "mysql": 12, "smb": 13, "telnet": 14,
    "rdp": 15, "vnc": 16, "tftp": 17, "ntp": 18, "scan": 19,
}

STATE_ENC = {"FIN": 1, "INT": 2, "CON": 3, "REQ": 4, "RST": 5, "other": 0}

# logtype → (proto_str, service_str)
LOGTYPE_PROTO: dict = {
    1000:  ("tcp", "scan"),
    2000:  ("tcp", "ftp"),
    3000:  ("tcp", "http"),
    4000:  ("tcp", "ssh"),
    5000:  ("tcp", "telnet"),
    6000:  ("tcp", "http"),
    8000:  ("tcp", "smb"),
    9000:  ("tcp", "mysql"),
    10001: ("udp", "tftp"),
    11000: ("udp", "ntp"),
    13000: ("tcp", "vnc"),
}

# logtype → (spkts, dpkts) estimates
LOGTYPE_PKTS: dict = {
    1000: (5, 0), 2000: (6, 8), 3000: (8, 6), 4000: (10, 8),
    5000: (5, 4), 6000: (4, 4), 8000: (12, 10), 9000: (6, 5),
    10001: (1, 1), 11000: (1, 1), 13000: (8, 6),
}

# logtype → (sbytes, dbytes) estimates
LOGTYPE_BYTES: dict = {
    1000: (200, 0), 2000: (500, 800), 3000: (1000, 3000),
    4000: (2000, 2000), 5000: (300, 400), 6000: (800, 2000),
    8000: (1500, 2000), 9000: (600, 500), 10001: (100, 100),
    11000: (100, 200), 13000: (1000, 1200),
}

# logtype → connection state string
LOGTYPE_STATE: dict = {
    1000: "INT",   # incomplete — portscan
    3000: "FIN",   # HTTP completes
    6000: "FIN",
}


# ---------------------------------------------------------------------------
# Rolling connection tracker (for ct_* features)
# ---------------------------------------------------------------------------

class SessionTracker:
    """
    Maintains a rolling window of the last `window` connection events.
    Used to approximate UNSW-NB15 context-count (ct_*) features.
    """

    def __init__(self, window: int = 100):
        self._events: deque = deque(maxlen=window)

    def add(self, src: str, dst: str, dst_port: int, service: str, state: str):
        self._events.append(
            {"src": src, "dst": dst, "port": dst_port,
             "service": service, "state": state}
        )

    # ----- count helpers -----
    def ct_src_ltm(self, src: str) -> int:
        return sum(1 for e in self._events if e["src"] == src)

    def ct_dst_ltm(self, dst: str) -> int:
        return sum(1 for e in self._events if e["dst"] == dst)

    def ct_srv_src(self, service: str, src: str) -> int:
        return sum(1 for e in self._events
                   if e["service"] == service and e["src"] == src)

    def ct_srv_dst(self, service: str, dst: str) -> int:
        return sum(1 for e in self._events
                   if e["service"] == service and e["dst"] == dst)

    def ct_dst_src_ltm(self, src: str, dst: str) -> int:
        return sum(1 for e in self._events
                   if e["src"] == src and e["dst"] == dst)

    def ct_src_dport_ltm(self, src: str, dst_port: int) -> int:
        return sum(1 for e in self._events
                   if e["src"] == src and e["port"] == dst_port)

    def ct_dst_sport_ltm(self, dst: str) -> int:
        # OpenCanary doesn't expose src_port consistently; proxy with dst count
        return sum(1 for e in self._events if e["dst"] == dst)

    def ct_state_ttl(self, state: str) -> int:
        return sum(1 for e in self._events if e["state"] == state)


# Module-level singleton tracker (in-process stateful usage)
_tracker = SessionTracker()


# ---------------------------------------------------------------------------
# Main parsing function
# ---------------------------------------------------------------------------

def parse_log_event(
    event: dict,
    tracker: Optional[SessionTracker] = None,
) -> SessionFeatures:
    """
    Convert a single OpenCanary log event (already parsed from JSON) into a
    UNSW-NB15 SessionFeatures instance.

    The mapping is approximate: OpenCanary records discrete honeypot events,
    not full packet-capture flows, so several UNSW-NB15 flow-level features
    are estimated from known packet/byte profiles per logtype.
    """
    if tracker is None:
        tracker = _tracker

    logtype  = int(event.get("logtype", 6000))
    src_host = str(event.get("src_host", "0.0.0.0"))
    src_port = int(event.get("src_port", 0))
    dst_host = str(event.get("dst_host", "0.0.0.0"))
    dst_port = int(event.get("dst_port", 80))
    logdata  = event.get("logdata") or {}

    # --- protocol / service ---
    proto_str, service_str = LOGTYPE_PROTO.get(logtype, ("tcp", "-"))
    proto_enc   = PROTO_ENC.get(proto_str, 1)
    service_enc = SERVICE_ENC.get(service_str, 0)

    # --- state ---
    state_str = LOGTYPE_STATE.get(logtype, "CON")
    state_enc = STATE_ENC.get(state_str, 0)

    # --- packet & byte counts ---
    spkts, dpkts = LOGTYPE_PKTS.get(logtype, (4, 4))
    sbytes, dbytes = LOGTYPE_BYTES.get(logtype, (500, 500))

    # Inflate sbytes if logdata payload is larger than the default estimate
    if isinstance(logdata, dict):
        payload_len = len(str(logdata).encode("utf-8", errors="replace"))
        sbytes = max(sbytes, payload_len + 100)

    # --- timing ---
    # OpenCanary events are instantaneous; assign short typical durations
    dur = 0.1 if logtype == 1000 else 0.5

    # --- derived rate features ---
    rate   = sbytes / dur if dur > 0 else 0.0
    sload  = (sbytes * 8) / dur if dur > 0 else 0.0
    dload  = (dbytes * 8) / dur if dur > 0 else 0.0
    smean  = sbytes / spkts if spkts > 0 else 0.0
    dmean  = dbytes / dpkts if dpkts > 0 else 0.0
    sinpkt = (dur / spkts) * 1000 if spkts > 0 else 0.0
    dinpkt = (dur / dpkts) * 1000 if dpkts > 0 else 0.0

    # --- service-specific features ---
    is_ftp_login      = 1 if logtype == 2000 else 0
    ct_ftp_cmd        = 1 if logtype == 2000 else 0
    ct_flw_http_mthd  = 1 if logtype in (3000, 6000) else 0
    trans_depth       = 1 if logtype in (3000, 6000) else 0

    response_body_len = 0
    if logtype in (3000, 6000) and isinstance(logdata, dict):
        response_body_len = int(logdata.get("CONTENT_LENGTH", 0) or 0)

    # --- update tracker, then compute ct_* features ---
    tracker.add(src_host, dst_host, dst_port, service_str, state_str)

    _ct_src_ltm       = tracker.ct_src_ltm(src_host)
    _ct_dst_ltm       = tracker.ct_dst_ltm(dst_host)
    _ct_srv_src       = tracker.ct_srv_src(service_str, src_host)
    _ct_srv_dst       = tracker.ct_srv_dst(service_str, dst_host)
    _ct_dst_src_ltm   = tracker.ct_dst_src_ltm(src_host, dst_host)
    _ct_src_dport_ltm = tracker.ct_src_dport_ltm(src_host, dst_port)
    _ct_dst_sport_ltm = tracker.ct_dst_sport_ltm(dst_host)
    _ct_state_ttl     = tracker.ct_state_ttl(state_str)
    is_sm_ips_ports   = 1 if _ct_dst_src_ltm > 1 else 0

    is_tcp = proto_str == "tcp"

    return SessionFeatures(
        dur=dur,
        proto=proto_enc,
        service=service_enc,
        state=state_enc,
        spkts=spkts,
        dpkts=dpkts,
        sbytes=sbytes,
        dbytes=dbytes,
        rate=rate,
        sttl=64,
        dttl=128 if is_tcp else 64,
        sload=sload,
        dload=dload,
        sloss=0,
        dloss=0,
        sinpkt=sinpkt,
        dinpkt=dinpkt,
        sjit=0.0,
        djit=0.0,
        swin=8192 if is_tcp else 0,
        stcpb=0,
        dtcpb=0,
        dwin=8192 if is_tcp else 0,
        tcprtt=0.05 if is_tcp else 0.0,
        synack=0.02 if is_tcp else 0.0,
        ackdat=0.02 if is_tcp else 0.0,
        smean=smean,
        dmean=dmean,
        trans_depth=trans_depth,
        response_body_len=response_body_len,
        ct_srv_src=_ct_srv_src,
        ct_state_ttl=_ct_state_ttl,
        ct_dst_ltm=_ct_dst_ltm,
        ct_src_dport_ltm=_ct_src_dport_ltm,
        ct_dst_sport_ltm=_ct_dst_sport_ltm,
        ct_dst_src_ltm=_ct_dst_src_ltm,
        is_ftp_login=is_ftp_login,
        ct_ftp_cmd=ct_ftp_cmd,
        ct_flw_http_mthd=ct_flw_http_mthd,
        ct_src_ltm=_ct_src_ltm,
        ct_srv_dst=_ct_srv_dst,
        is_sm_ips_ports=is_sm_ips_ports,
    )


def parse_log_line(
    line: str,
    tracker: Optional[SessionTracker] = None,
) -> Optional[dict]:
    """
    Parse one text line from an OpenCanary log file.

    Returns a dict with:
      - features:  {feature_name: float, ...}  (UNSW-NB15 vector)
      - src_host:  str
      - dst_host:  str
      - dst_port:  int
      - logtype:   int
      - logdata:   dict  (raw OpenCanary event payload)

    Returns None for blank lines or non-JSON lines.
    """
    line = line.strip()
    if not line:
        return None
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None

    sf = parse_log_event(event, tracker=tracker)
    feature_vec = sf.to_array().tolist()
    return {
        "features": dict(zip(FEATURE_NAMES, feature_vec)),
        "src_host": str(event.get("src_host", "")),
        "dst_host": str(event.get("dst_host", "")),
        "dst_port": int(event.get("dst_port", 0)),
        "logtype":  int(event.get("logtype", 0)),
        "logdata":  event.get("logdata", {}),
    }
