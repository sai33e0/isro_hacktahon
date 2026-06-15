"""End-to-end smoke test: run the full pipeline on a synthetic light curve."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ps7.classifier_sklearn import XGBoostClassifier
from ps7.classifier_ensemble import HybridEnsemble
from ps7.data_loader import LightCurve
from ps7.pipeline import Pipeline

# Reuse the conftest synthetic builder
sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
from conftest import _make_transit_lc  # type: ignore


def main() -> int:
    print("Building synthetic planet-transit light curve...")
    lc = _make_transit_lc(period=3.2, duration_hours=2.5, depth_ppm=1500.0, baseline_days=27.0, v_shape=False)
    print(f"  {lc}")

    # Train a tiny XGBoost on a synthetic two-class dataset so the ensemble has a model
    print("Training a tiny XGBoost on synthetic features...")
    rng = np.random.default_rng(0)
    X = []
    y = []
    for label, center in [("planet_candidate", 0.0), ("eclipsing_binary", 3.0), ("grazing_transit", 1.5), ("instrumental_artifact", 2.0)]:
        for _ in range(40):
            X.append(center + 0.5 * rng.standard_normal(23))
            y.append(label)
    X = np.array(X)
    clf = XGBoostClassifier(n_estimators=100, max_depth=4)
    clf.fit(X, y)
    ensemble = HybridEnsemble(xgb=clf, cnn=None, w_xgb=1.0, w_cnn=0.0)

    print("Running full pipeline...")
    pipe = Pipeline(ensemble=ensemble, detrend_method="biweight", detrend_window_days=0.5)
    result = pipe.run(lc, make_plots=True, plot_dir=Path("plots_smoke"), use_two_pass=False)
    out = result.to_json_dict()
    print("\n=== Pipeline result ===")
    print(json.dumps(out, indent=2))
    assert out["label"] in {"planet_candidate", "eclipsing_binary", "grazing_transit", "instrumental_artifact"}
    assert 0.0 < out["confidence"] <= 1.0
    assert out["period_days"] > 0
    assert out["duration_hours"] > 0
    assert out["sigma"] > 0
    print("\nSmoke test passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
