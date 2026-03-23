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
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 30,
        batch_size: int = 256,
        lr: float = 1e-3,
        class_weight=None,
        val_data=None,
        patience: int = 10,
    ) -> dict:
        """
        Train the classifier.

        Args:
            class_weight: None | 'balanced' | 1-D array length NUM_CLASSES.
                'balanced' weights each class inversely to its frequency,
                which matters here because Normal dominates the UNSW-NB15
                distribution (~35 %) while Shellcode / Worms are rare.
            val_data:     Optional (X_val, y_val) used for early stopping and
                          scheduling the LR on validation loss instead of
                          training loss.
            patience:     Epochs of no val-loss improvement before stopping.

        Returns:
            dict with 'train_loss' and 'val_loss' lists (one entry per epoch).
        """
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        weight_tensor = None
        if class_weight is not None:
            if class_weight == "balanced":
                from sklearn.utils.class_weight import compute_class_weight
                cw = compute_class_weight("balanced", classes=np.unique(y), y=y)
                weight_tensor = torch.tensor(cw, dtype=torch.float32).to(self.device)
            else:
                weight_tensor = torch.tensor(
                    np.array(class_weight, dtype=np.float32)
                ).to(self.device)

        self.model = ThreatNet().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
        # label_smoothing=0.05 prevents overconfident predictions on the
        # many-class imbalanced setting without hurting accuracy much.
        criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_scaled), torch.tensor(y, dtype=torch.long)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None
        train_losses: list = []
        val_losses:   list = []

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
            train_losses.append(avg_loss)

            if val_data is not None:
                X_val_np, y_val_np = val_data
                X_val_s = torch.tensor(
                    self.scaler.transform(X_val_np).astype(np.float32)
                ).to(self.device)
                y_val_t = torch.tensor(y_val_np, dtype=torch.long).to(self.device)
                self.model.eval()
                with torch.no_grad():
                    val_loss = criterion(self.model(X_val_s), y_val_t).item()
                self.model.train()
                val_losses.append(val_loss)
                scheduler.step(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  Early stopping at epoch {epoch}  (best val_loss={best_val_loss:.4f})")
                        break
            else:
                scheduler.step(avg_loss)

            if epoch % 5 == 0 or epoch == 1:
                val_str = f"  val_loss={val_losses[-1]:.4f}" if val_losses else ""
                print(f"  Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}{val_str}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return {"train_loss": train_losses, "val_loss": val_losses}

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
