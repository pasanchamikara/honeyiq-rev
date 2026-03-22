"""Tests for the threat classifier."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest
import torch

from app.features import NUM_FEATURES, NUM_CLASSES, ATTACK_CATEGORIES
from app.classifier import ThreatClassifier, ThreatNet


class TestThreatNet:
    def test_output_shape(self):
        model = ThreatNet()
        model.eval()
        x = torch.randn(8, NUM_FEATURES)
        out = model(x)
        assert out.shape == (8, NUM_CLASSES)

    def test_single_sample(self):
        model = ThreatNet()
        model.eval()
        x = torch.randn(1, NUM_FEATURES)
        out = model(x)
        assert out.shape == (1, NUM_CLASSES)


class TestThreatClassifier:
    @pytest.fixture
    def trained_clf(self):
        np.random.seed(0)
        n = 500
        X = np.random.randn(n, NUM_FEATURES).astype(np.float32)
        y = np.random.randint(0, NUM_CLASSES, n)
        clf = ThreatClassifier()
        clf.fit(X, y, epochs=3, batch_size=64)
        return clf, X, y

    def test_fit_predict_shape(self, trained_clf):
        clf, X, y = trained_clf
        preds = clf.predict(X)
        assert preds.shape == (len(X),)
        assert preds.min() >= 0
        assert preds.max() < NUM_CLASSES

    def test_predict_proba_sums_to_one(self, trained_clf):
        clf, X, _ = trained_clf
        probs = clf.predict_proba(X[:10])
        assert probs.shape == (10, NUM_CLASSES)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_single_keys(self, trained_clf):
        clf, X, _ = trained_clf
        result = clf.predict_single(X[0])
        assert "label" in result
        assert "attack_cat" in result
        assert "threat_level" in result
        assert "confidence" in result
        assert "probabilities" in result
        assert result["attack_cat"] in ATTACK_CATEGORIES

    def test_save_load(self, trained_clf, tmp_path):
        clf, X, _ = trained_clf
        model_path = str(tmp_path / "classifier.pt")
        scaler_path = str(tmp_path / "scaler.pkl")
        clf.save(model_path, scaler_path)

        clf2 = ThreatClassifier()
        clf2.load(model_path, scaler_path)
        preds1 = clf.predict(X[:20])
        preds2 = clf2.predict(X[:20])
        np.testing.assert_array_equal(preds1, preds2)
