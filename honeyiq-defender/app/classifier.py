"""
Threat classifier for HoneyIQ Defender.

Architecture: two-layer PyTorch MLP with softmax output over 10 UNSW-NB15
attack categories. A scikit-learn StandardScaler preprocesses features
before being passed to the network.

Model persistence:
  - Scaler:  models/scaler.pkl  (joblib)
  - Network: models/classifier.pt (torch state_dict)
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .features import NUM_FEATURES, NUM_CLASSES, IDX_TO_CATEGORY, THREAT_LEVEL

SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "..", "models", "classifier.pt")


class ThreatNet(nn.Module):
    """Feed-forward classifier for UNSW-NB15 attack categories."""

    def __init__(self, input_dim: int = NUM_FEATURES, hidden_dim: int = 128,
                 num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ThreatClassifier:
    """Wrapper that handles scaling, inference and model I/O."""

    def __init__(self):
        self.model: Optional[ThreatNet] = None
        self.scaler = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Model I/O
    # ------------------------------------------------------------------
    def load(self, model_path: str = MODEL_PATH, scaler_path: str = SCALER_PATH):
        import joblib
        self.scaler = joblib.load(scaler_path)
        self.model = ThreatNet().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def save(self, model_path: str = MODEL_PATH, scaler_path: str = SCALER_PATH):
        import joblib
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.scaler, scaler_path)
        torch.save(self.model.state_dict(), model_path)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = 30, batch_size: int = 256, lr: float = 1e-3):
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        self.model = ThreatNet().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
        criterion = nn.CrossEntropyLoss()

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_scaled), torch.tensor(y, dtype=torch.long)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
            avg_loss = total_loss / len(dataset)
            scheduler.step(avg_loss)
            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities (n_samples, NUM_CLASSES)."""
        assert self.model is not None and self.scaler is not None, "Model not loaded"
        X_scaled = self.scaler.transform(X).astype(np.float32)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X_scaled).to(self.device))
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def predict_single(self, feature_vector: np.ndarray) -> dict:
        """
        Classify a single session vector (shape: (NUM_FEATURES,)).
        Returns dict with category, label, threat_level, confidence.
        """
        probs = self.predict_proba(feature_vector.reshape(1, -1))[0]
        label = int(probs.argmax())
        category = IDX_TO_CATEGORY[label]
        return {
            "label": label,
            "attack_cat": category,
            "threat_level": THREAT_LEVEL[category],
            "confidence": float(probs[label]),
            "probabilities": {IDX_TO_CATEGORY[i]: float(p) for i, p in enumerate(probs)},
        }
