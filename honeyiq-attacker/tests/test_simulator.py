"""Tests for the attack simulator and labeler."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import pytest

from app.simulator import generate_sessions
from app.features import (
    ATTACK_CATEGORIES, CATEGORY_TO_IDX, NUM_FEATURES, FEATURE_NAMES, THREAT_LEVEL
)
from app.labeler import infer_label_from_features, label_session


class TestGenerateSessions:
    def test_shape(self):
        df = generate_sessions(n_samples=200, seed=0)
        assert len(df) == 200
        assert "label" in df.columns
        assert "attack_cat" in df.columns
        for name in FEATURE_NAMES:
            assert name in df.columns

    def test_all_categories_present(self):
        df = generate_sessions(n_samples=5000, seed=1)
        present = set(df["attack_cat"].unique())
        for cat in ATTACK_CATEGORIES:
            assert cat in present, f"Category {cat} missing from generated data"

    def test_label_consistency(self):
        df = generate_sessions(n_samples=500, seed=2)
        for _, row in df.iterrows():
            assert row["label"] == CATEGORY_TO_IDX[row["attack_cat"]]

    def test_reproducibility(self):
        df1 = generate_sessions(n_samples=100, seed=99)
        df2 = generate_sessions(n_samples=100, seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_feature_array_length(self):
        df = generate_sessions(n_samples=10, seed=3)
        assert len(FEATURE_NAMES) == NUM_FEATURES
        assert df[FEATURE_NAMES].shape[1] == NUM_FEATURES

    def test_no_nan(self):
        df = generate_sessions(n_samples=500, seed=4)
        assert not df[FEATURE_NAMES].isnull().any().any()


class TestLabeler:
    def test_label_session_returns_correct_index(self):
        for i, cat in enumerate(ATTACK_CATEGORIES):
            assert label_session(None, cat) == i

    def test_infer_normal(self):
        from app.features import SessionFeatures
        f = SessionFeatures(spkts=1, dpkts=1, dur=0.1)
        assert infer_label_from_features(f) == "Normal"

    def test_infer_dos(self):
        from app.features import SessionFeatures
        f = SessionFeatures(rate=10000, spkts=1000, sloss=100)
        assert infer_label_from_features(f) == "DoS"


class TestThreatLevels:
    def test_all_categories_have_threat_level(self):
        for cat in ATTACK_CATEGORIES:
            assert cat in THREAT_LEVEL

    def test_threat_ordering(self):
        assert THREAT_LEVEL["Normal"] == 0
        assert THREAT_LEVEL["Reconnaissance"] < THREAT_LEVEL["Exploits"]
        assert THREAT_LEVEL["Backdoors"] == THREAT_LEVEL["Worms"] == 4
