"""Tests for the feature extractor."""
from __future__ import annotations

import numpy as np
import pytest

from ps7.detrend import detrend
from ps7.features import FEATURE_COLUMNS, extract_features
from ps7.period_search import PeriodResult
from ps7.shape_fit import TrapezoidFit, fit_trapezoid


def _fake_period() -> PeriodResult:
    return PeriodResult(
        period_days=3.2, t0_btjd=1.4, duration_hours=2.5, depth_ppm=1500.0,
        snr=12.0, power=200.0, sde=8.0, false_alarm_probability=1e-5,
        method="synthetic", converged=True,
    )


def test_feature_vector_has_canonical_columns(trapezoid_lc):
    lc = trapezoid_lc.clean()
    det = detrend(lc, method="biweight", window_length=0.5)
    period = _fake_period()
    trap = fit_trapezoid(det, period=period.period_days, t0=period.t0_btjd, duration_hours_guess=period.duration_hours)
    fv = extract_features(det, period, trap)
    arr = fv.to_array()
    assert arr.shape == (len(FEATURE_COLUMNS),)
    assert np.all(np.isfinite(arr))


def test_vshape_metric_higher_for_vshape(trapezoid_lc, vshape_lc):
    from ps7.features import _v_shape_metric

    # Both have the same period/duration; V-shape should have a higher score
    t = trapezoid_lc.time
    period = 3.2
    t0 = 1.4
    duration = 2.5 / 24.0
    phase_t = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    s_trap = _v_shape_metric(phase_t, trapezoid_lc.flux, t0, period, duration)
    s_v = _v_shape_metric(phase_t, vshape_lc.flux, t0, period, duration)
    assert s_v > s_trap
