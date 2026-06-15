"""Tests for the trapezoid fitter and the synthetic light curves."""
from __future__ import annotations

import numpy as np
import pytest

from ps7.detrend import detrend
from ps7.shape_fit import trapezoid_model, fit_trapezoid


def test_trapezoid_model_zero_depth():
    t = np.linspace(-1, 1, 100)
    f = trapezoid_model(t, depth=0.0, t_center=0.0, duration=0.5, ingress=0.1)
    assert np.allclose(f, 1.0)


def test_trapezoid_model_flat_bottom():
    t = np.array([-0.4, -0.1, 0.0, 0.1, 0.4])
    f = trapezoid_model(t, depth=0.01, t_center=0.0, duration=0.4, ingress=0.1)
    assert np.isclose(f[2], 0.99)  # center is in flat bottom
    assert np.isclose(f[0], 1.0)   # outside transit
    assert np.isclose(f[4], 1.0)


def test_trapezoid_model_ingress_too_large_returns_baseline():
    t = np.linspace(-1, 1, 50)
    f = trapezoid_model(t, depth=0.01, t_center=0.0, duration=0.4, ingress=0.3)  # ingress > duration/2
    assert np.allclose(f, 1.0)


def test_fit_trapezoid_recovers_known_depth(trapezoid_lc):
    lc = trapezoid_lc.clean()
    det = detrend(lc, method="biweight", window_length=0.5)
    fit = fit_trapezoid(det, period=3.2, t0=1.4, duration_hours_guess=2.5)
    assert fit.converged
    # Depth was 1500 ppm; we should recover within 50%
    assert 0.5e-3 < fit.depth < 3.0e-3
    # Duration should be ~2.5h
    assert 1.5 < fit.duration_hours < 4.0
