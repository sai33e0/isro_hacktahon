"""XGBoost classifier on hand-crafted features."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from ._logging import get_logger
from .features import FEATURE_COLUMNS, FeatureVector

log = get_logger(__name__)

CLASS_LABELS: List[str] = [
    "planet_candidate",
    "eclipsing_binary",
    "grazing_transit",
    "instrumental_artifact",
]


@dataclass
class ClassifierPrediction:
    """Single prediction from the XGBoost classifier."""

    label: str
    confidence: float
    probabilities: dict


class XGBoostClassifier:
    """XGBoost wrapper for transit classification.

    Trains a multi-class softprob classifier on the hand-crafted features.
    """

    def __init__(self, n_estimators: int = 500, max_depth: int = 6, learning_rate: float = 0.05):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "objective": "multi:softprob",
            "num_class": len(CLASS_LABELS),
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "n_jobs": -1,
        }
        self.model = None  # filled in fit()
        self.label_to_idx = {lab: i for i, lab in enumerate(CLASS_LABELS)}
        self.idx_to_label = {i: lab for lab, i in self.label_to_idx.items()}

    def fit(
        self,
        X: np.ndarray,
        y_labels: List[str],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[List[str]] = None,
        early_stopping_rounds: Optional[int] = None,
    ) -> "XGBoostClassifier":
        import xgboost as xgb  # type: ignore

        y = np.array([self.label_to_idx[l] for l in y_labels], dtype=np.int32)
        kwargs = dict(self.params)
        eval_set = None
        if X_val is not None and y_val is not None:
            y_v = np.array([self.label_to_idx[l] for l in y_val], dtype=np.int32)
            eval_set = [(X_val, y_v)]
            if early_stopping_rounds is not None:
                kwargs["early_stopping_rounds"] = early_stopping_rounds
        self.model = xgb.XGBClassifier(**kwargs)
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        log.info("XGBoost trained on %d samples, %d features", X.shape[0], X.shape[1])
        return self

    def predict(self, fv: FeatureVector | np.ndarray) -> ClassifierPrediction:
        if isinstance(fv, FeatureVector):
            X = fv.to_array().reshape(1, -1)
        else:
            arr = np.asarray(fv, dtype=np.float64)
            if arr.ndim == 1:
                X = arr.reshape(1, -1)
            else:
                X = arr
        proba = self.model.predict_proba(X)
        # If multiple rows, return the prediction for the first
        first = proba[0]
        idx = int(np.argmax(first))
        return ClassifierPrediction(
            label=self.idx_to_label[idx],
            confidence=float(first[idx]),
            probabilities={self.idx_to_label[i]: float(p) for i, p in enumerate(first)},
        )

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump({"model": self.model, "label_to_idx": self.label_to_idx}, path)
        log.info("Saved XGBoost model to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostClassifier":
        import joblib

        blob = joblib.load(path)
        inst = cls()
        inst.model = blob["model"]
        inst.label_to_idx = blob["label_to_idx"]
        inst.idx_to_label = {i: lab for lab, i in inst.label_to_idx.items()}
        return inst
