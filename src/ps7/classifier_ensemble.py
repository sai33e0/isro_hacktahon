"""Soft-vote ensemble of XGBoost and CNN classifiers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ._logging import get_logger
from .classifier_cnn import CNNClassifier, FoldedSample
from .classifier_sklearn import CLASS_LABELS, ClassifierPrediction, XGBoostClassifier
from .features import FeatureVector

log = get_logger(__name__)


@dataclass
class EnsemblePrediction:
    label: str
    confidence: float
    probabilities: dict
    xgb_label: str
    xgb_confidence: float
    cnn_label: str
    cnn_confidence: float
    weights: dict


class HybridEnsemble:
    """Weighted soft-vote ensemble of XGBoost and CNN predictions."""

    def __init__(
        self,
        xgb: XGBoostClassifier,
        cnn: Optional[CNNClassifier] = None,
        w_xgb: float = 0.5,
        w_cnn: float = 0.5,
    ):
        self.xgb = xgb
        self.cnn = cnn
        self.w_xgb = w_xgb
        self.w_cnn = w_cnn if cnn is not None else 0.0
        if self.w_xgb + self.w_cnn == 0:
            raise ValueError("At least one of w_xgb / w_cnn must be positive")
        s = self.w_xgb + self.w_cnn
        self.w_xgb /= s
        self.w_cnn /= s

    def predict(
        self,
        features: FeatureVector,
        folded: Optional[FoldedSample] = None,
    ) -> EnsemblePrediction:
        xgb_pred = self.xgb.predict(features)
        combined = {lab: self.w_xgb * xgb_pred.probabilities[lab] for lab in CLASS_LABELS}
        cnn_pred = None
        if self.cnn is not None and folded is not None:
            cnn_pred = self.cnn.predict(folded)
            for lab in CLASS_LABELS:
                combined[lab] += self.w_cnn * cnn_pred.probabilities[lab]
        label = max(combined, key=combined.get)
        return EnsemblePrediction(
            label=label,
            confidence=float(combined[label]),
            probabilities=combined,
            xgb_label=xgb_pred.label,
            xgb_confidence=xgb_pred.confidence,
            cnn_label=cnn_pred.label if cnn_pred else "n/a",
            cnn_confidence=cnn_pred.confidence if cnn_pred else 0.0,
            weights={"xgb": self.w_xgb, "cnn": self.w_cnn},
        )
