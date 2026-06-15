"""Tests for the XGBoost classifier on a small synthetic dataset."""
from __future__ import annotations

import numpy as np
import pytest

from ps7.classifier_sklearn import CLASS_LABELS, XGBoostClassifier


def _make_synthetic_dataset(n_per_class: int = 30, seed: int = 0):
    """Build a linearly-separable synthetic feature set per class."""
    rng = np.random.default_rng(seed)
    feats = []
    labels = []
    centers = {
        "planet_candidate": [0.0, 0.0, 0.0, 0.0],
        "eclipsing_binary": [3.0, 0.0, 0.0, 0.0],
        "grazing_transit": [0.0, 3.0, 0.0, 0.0],
        "instrumental_artifact": [0.0, 0.0, 3.0, 0.0],
    }
    n_features = 23
    for lab, c in centers.items():
        center = np.array(c + [0.0] * (n_features - len(c)))
        X = center + 0.5 * rng.standard_normal((n_per_class, n_features))
        for row in X:
            feats.append(row)
            labels.append(lab)
    return np.array(feats), labels


def test_xgboost_trains_and_predicts():
    X, y = _make_synthetic_dataset()
    clf = XGBoostClassifier(n_estimators=100, max_depth=4)
    clf.fit(X, y)
    pred = clf.predict(X[:5])
    assert pred.label in CLASS_LABELS
    assert 0.0 <= pred.confidence <= 1.0
    assert set(pred.probabilities.keys()) == set(CLASS_LABELS)


def test_xgboost_recovers_known_separation():
    X, y = _make_synthetic_dataset(n_per_class=50, seed=1)
    # 80/20 split
    n = len(y)
    idx = np.arange(n)
    np.random.default_rng(2).shuffle(idx)
    train_idx, test_idx = idx[: int(0.8 * n)], idx[int(0.8 * n):]
    clf = XGBoostClassifier(n_estimators=200, max_depth=6)
    clf.fit(X[train_idx], [y[i] for i in train_idx])
    correct = 0
    for i in test_idx:
        pred = clf.predict(X[i])
        if pred.label == y[i]:
            correct += 1
    accuracy = correct / len(test_idx)
    assert accuracy >= 0.7  # separable data should be highly accurate
