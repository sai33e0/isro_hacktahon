"""Tests for the data loader."""
from __future__ import annotations

import numpy as np
import pytest

from ps7.data_loader import LightCurve


def test_lightcurve_clean_preserves_inliers():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    f = np.array([1.0, 1.0, np.nan, 1.0, 1.0])
    e = np.array([0.001, 0.001, 0.001, 0.001, 0.001])
    q = np.array([0, 0, 0, 4, 0])  # index 3 has a quality flag
    lc = LightCurve(time=t, flux=f, flux_err=e, quality=q, tic_id=1)
    cleaned = lc.clean()
    assert cleaned.n_points == 3  # 1 nan + 1 quality flag dropped
    assert cleaned.baseline_days == 4.0


def test_lightcurve_baseline_days():
    t = np.linspace(0, 27, 100)
    f = np.ones_like(t)
    e = np.ones_like(t) * 0.001
    lc = LightCurve(time=t, flux=f, flux_err=e, quality=np.zeros_like(t, dtype=np.int32))
    assert 26.0 < lc.baseline_days < 28.0
