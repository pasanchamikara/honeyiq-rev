"""Tests for the OpenCanary log parser."""
import json
import pytest

from app.log_parser import parse_log_event, parse_log_line, SessionTracker
from app.features import FEATURE_NAMES, NUM_FEATURES


# ---------------------------------------------------------------------------
# Sample OpenCanary events
# ---------------------------------------------------------------------------

SSH_EVENT = {
    "dst_host": "192.168.1.10",
    "dst_port": 22,
    "src_host": "10.0.0.5",
    "src_port": 54321,
    "logtype": 4000,
    "logdata": {"USERNAME": "root", "PASSWORD": "toor"},
    "local_time": "2024-01-01 12:00:00.000000",
    "utc_time": "2024-01-01 12:00:00.000000",
    "node_id": "opencanary-1",
}

HTTP_EVENT = {
    "dst_host": "192.168.1.10",
    "dst_port": 80,
    "src_host": "10.0.0.7",
    "src_port": 60000,
    "logtype": 6000,
    "logdata": {"PATH": "/admin", "USERAGENT": "curl/7.81.0", "CONTENT_LENGTH": 512},
    "local_time": "2024-01-01 12:01:00.000000",
    "utc_time": "2024-01-01 12:01:00.000000",
}

PORTSCAN_EVENT = {
    "dst_host": "192.168.1.10",
    "dst_port": 0,
    "src_host": "10.0.0.9",
    "src_port": 0,
    "logtype": 1000,
    "logdata": {},
    "local_time": "2024-01-01 12:02:00.000000",
    "utc_time": "2024-01-01 12:02:00.000000",
}

FTP_EVENT = {
    "dst_host": "192.168.1.10",
    "dst_port": 21,
    "src_host": "10.0.0.5",
    "src_port": 55000,
    "logtype": 2000,
    "logdata": {"USERNAME": "anonymous", "PASSWORD": "guest@"},
    "local_time": "2024-01-01 12:03:00.000000",
}


# ---------------------------------------------------------------------------
# Feature vector shape and completeness
# ---------------------------------------------------------------------------

def test_parse_returns_session_features():
    sf = parse_log_event(SSH_EVENT)
    vec = sf.to_array()
    assert vec.shape == (NUM_FEATURES,), f"Expected {NUM_FEATURES} features, got {vec.shape}"


def test_parse_no_nan():
    import numpy as np
    for event in [SSH_EVENT, HTTP_EVENT, PORTSCAN_EVENT, FTP_EVENT]:
        sf = parse_log_event(event)
        vec = sf.to_array()
        assert not np.isnan(vec).any(), f"NaN in features for logtype {event['logtype']}"


def test_parse_no_inf():
    import numpy as np
    sf = parse_log_event(SSH_EVENT)
    vec = sf.to_array()
    assert not np.isinf(vec).any()


# ---------------------------------------------------------------------------
# Protocol / service encoding
# ---------------------------------------------------------------------------

def test_ssh_event_service_encoding():
    from app.log_parser import SERVICE_ENC
    sf = parse_log_event(SSH_EVENT)
    assert sf.service == SERVICE_ENC["ssh"]


def test_http_event_service_encoding():
    from app.log_parser import SERVICE_ENC
    sf = parse_log_event(HTTP_EVENT)
    assert sf.service == SERVICE_ENC["http"]


def test_portscan_has_zero_dpkts():
    sf = parse_log_event(PORTSCAN_EVENT)
    assert sf.dpkts == 0, "Portscan should have 0 response packets"


def test_ftp_login_flag():
    sf = parse_log_event(FTP_EVENT)
    assert sf.is_ftp_login == 1


def test_http_flw_http_mthd():
    sf = parse_log_event(HTTP_EVENT)
    assert sf.ct_flw_http_mthd == 1


def test_non_ftp_login_flag_zero():
    sf = parse_log_event(SSH_EVENT)
    assert sf.is_ftp_login == 0


# ---------------------------------------------------------------------------
# Response body length from HTTP logdata
# ---------------------------------------------------------------------------

def test_response_body_len_from_logdata():
    sf = parse_log_event(HTTP_EVENT)
    assert sf.response_body_len == 512


# ---------------------------------------------------------------------------
# Byte counts inflate when logdata payload is large
# ---------------------------------------------------------------------------

def test_sbytes_inflated_by_large_logdata():
    big_event = dict(SSH_EVENT)
    big_event["logdata"] = {"USERNAME": "x" * 5000}
    sf_big = parse_log_event(big_event)
    sf_normal = parse_log_event(SSH_EVENT)
    assert sf_big.sbytes > sf_normal.sbytes


# ---------------------------------------------------------------------------
# Session tracker (ct_* features)
# ---------------------------------------------------------------------------

def test_ct_src_ltm_increments():
    tracker = SessionTracker(window=100)
    for _ in range(5):
        sf = parse_log_event(SSH_EVENT, tracker=tracker)
    assert sf.ct_src_ltm == 5


def test_ct_src_ltm_different_sources_independent():
    tracker = SessionTracker(window=100)
    parse_log_event(SSH_EVENT, tracker=tracker)
    parse_log_event(HTTP_EVENT, tracker=tracker)   # different src_host
    sf = parse_log_event(SSH_EVENT, tracker=tracker)
    # tracker contains [SSH.src, HTTP.src, SSH.src] — SSH.src appears twice
    assert sf.ct_src_ltm == 2


def test_is_sm_ips_ports_set_after_repeat():
    tracker = SessionTracker(window=100)
    parse_log_event(SSH_EVENT, tracker=tracker)
    sf = parse_log_event(SSH_EVENT, tracker=tracker)
    assert sf.is_sm_ips_ports == 1


def test_tracker_window_rolls_over():
    tracker = SessionTracker(window=3)
    for _ in range(5):
        parse_log_event(SSH_EVENT, tracker=tracker)
    sf = parse_log_event(SSH_EVENT, tracker=tracker)
    # Tracker window is 3; after 6 total adds, only the last 3 are kept
    assert sf.ct_src_ltm <= 3


# ---------------------------------------------------------------------------
# parse_log_line helper
# ---------------------------------------------------------------------------

def test_parse_log_line_valid():
    line = json.dumps(SSH_EVENT)
    result = parse_log_line(line)
    assert result is not None
    assert "features" in result
    assert len(result["features"]) == NUM_FEATURES
    assert result["src_host"] == SSH_EVENT["src_host"]
    assert result["logtype"] == SSH_EVENT["logtype"]


def test_parse_log_line_blank():
    assert parse_log_line("") is None
    assert parse_log_line("   ") is None


def test_parse_log_line_non_json():
    assert parse_log_line("not json at all") is None


def test_parse_log_line_feature_names_match():
    line = json.dumps(HTTP_EVENT)
    result = parse_log_line(line)
    assert set(result["features"].keys()) == set(FEATURE_NAMES)
