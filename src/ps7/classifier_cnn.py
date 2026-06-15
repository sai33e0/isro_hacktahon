"""1D CNN classifier on phase-folded light curves.

Input: a phase-folded light curve of length 2*FWHM around the transit center,
      binned to a fixed length (default 1024), augmented with a secondary
      channel of phase (0..1).

Architecture: 4 convolutional blocks -> global pool -> MLP -> softprob.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from ._logging import get_logger
from .classifier_sklearn import CLASS_LABELS, ClassifierPrediction

log = get_logger(__name__)


@dataclass
class FoldedSample:
    """A phase-folded light-curve sample ready for the CNN."""

    flux: np.ndarray  # length L, normalized so OOT flux ~ 1
    mask: np.ndarray  # length L, 1 = observed, 0 = padded
    label: str = ""

    def to_tensor(self) -> np.ndarray:
        # 2 channels: flux, mask
        return np.stack([self.flux, self.mask], axis=0).astype(np.float32)


def fold_to_fixed_length(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float,
    length: int = 1024,
    n_transit_widths: float = 2.5,
) -> FoldedSample:
    """Bin a phase-folded light curve to a fixed length.

    The window covers +/- n_transit_widths * duration around the primary transit.
    """
    duration_d = duration_hours / 24.0
    half_window = n_transit_widths * 0.5 * duration_d
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    m = np.abs(phase) <= half_window
    rel = phase[m]
    f = flux[m]
    # Bin to fixed length
    bin_edges = np.linspace(-half_window, half_window, length + 1)
    bin_idx = np.digitize(rel, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, length - 1)
    binned = np.full(length, np.nan)
    counts = np.zeros(length)
    for i, b in enumerate(bin_idx):
        if 0 <= b < length:
            if np.isfinite(binned[b]):
                binned[b] += f[i]
                counts[b] += 1
            else:
                binned[b] = f[i]
                counts[b] = 1
    mask = counts > 0
    # Average per bin
    binned[mask] = binned[mask] / counts[mask]
    # Fill empty bins with 1.0 (baseline)
    binned[~mask] = 1.0
    return FoldedSample(flux=binned, mask=mask.astype(np.float32))


# Lazy import torch to keep package importable without it
def _build_model(n_classes: int, length: int = 1024):
    import torch
    import torch.nn as nn

    class TransitCNN(nn.Module):
        def __init__(self, n_classes: int, length: int):
            super().__init__()
            self.length = length
            self.features = nn.Sequential(
                nn.Conv1d(2, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=5, padding=2),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, n_classes),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return TransitCNN(n_classes, length)


class CNNClassifier:
    """PyTorch 1D CNN classifier on phase-folded light curves."""

    def __init__(self, length: int = 1024, device: str = "auto", lr: float = 1e-3):
        self.length = length
        self.lr = lr
        if device == "auto":
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.label_to_idx = {lab: i for i, lab in enumerate(CLASS_LABELS)}
        self.idx_to_label = {i: lab for lab, i in self.label_to_idx.items()}
        self.model = _build_model(len(CLASS_LABELS), length).to(self.device)

    def fit(
        self,
        samples: List[FoldedSample],
        labels: List[str],
        epochs: int = 30,
        batch_size: int = 64,
        val_samples: Optional[List[FoldedSample]] = None,
        val_labels: Optional[List[str]] = None,
    ) -> "CNNClassifier":
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        X = np.stack([s.to_tensor() for s in samples], axis=0)
        y = np.array([self.label_to_idx[l] for l in labels], dtype=np.int64)
        X_t = torch.from_numpy(X).float()
        y_t = torch.from_numpy(y).long()
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        best_val = float("inf")
        best_state = None
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                opt.step()
                train_loss += loss.item() * xb.size(0)
            sched.step()

            if val_samples is not None and val_labels is not None:
                val_loss = self._evaluate(val_samples, val_labels, criterion)
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                log.info("Epoch %d/%d  train_loss=%.4f  val_loss=%.4f", epoch + 1, epochs, train_loss / len(ds), val_loss)
            else:
                log.info("Epoch %d/%d  train_loss=%.4f", epoch + 1, epochs, train_loss / len(ds))

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def _evaluate(self, samples: List[FoldedSample], labels: List[str], criterion) -> float:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        X = np.stack([s.to_tensor() for s in samples], axis=0)
        y = np.array([self.label_to_idx[l] for l in labels], dtype=np.int64)
        X_t = torch.from_numpy(X).float()
        y_t = torch.from_numpy(y).long()
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        self.model.eval()
        loss = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                logits = self.model(xb)
                loss += criterion(logits, yb).item() * xb.size(0)
        return loss / len(ds)

    def predict(self, sample: FoldedSample) -> ClassifierPrediction:
        import torch

        self.model.eval()
        with torch.no_grad():
            x = torch.from_numpy(sample.to_tensor()).float().unsqueeze(0).to(self.device)
            logits = self.model(x)
            proba = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        idx = int(np.argmax(proba))
        return ClassifierPrediction(
            label=self.idx_to_label[idx],
            confidence=float(proba[idx]),
            probabilities={self.idx_to_label[i]: float(p) for i, p in enumerate(proba)},
        )

    def save(self, path: str | Path) -> None:
        import torch

        torch.save({
            "model_state": self.model.state_dict(),
            "label_to_idx": self.label_to_idx,
            "length": self.length,
        }, path)
        log.info("Saved CNN model to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "CNNClassifier":
        import torch

        blob = torch.load(path, map_location="cpu", weights_only=False)
        inst = cls(length=blob["length"], device=device)
        inst.model.load_state_dict(blob["model_state"])
        inst.label_to_idx = blob["label_to_idx"]
        inst.idx_to_label = {i: lab for lab, i in inst.label_to_idx.items()}
        inst.model.to(inst.device)
        return inst
