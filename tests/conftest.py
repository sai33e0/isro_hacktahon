"""Shared pytest fixtures for synthetic TESS-like light curves."""
from __future__ import annotations

import numpy as np
import pytest

from ps7.data_loader import LightCurve


def _make_transit_lc(
    period: float = 3.2,
    duration_hours: float = 2.5,
    depth_ppm: float = 1500.0,
    baseline_days: float = 27.0,
    cadence_min: float = 2.0,
    scatter_ppm: float = 200.0,
    rng_seed: int = 0,
    v_shape: bool = False,
) -> LightCurve:
    """Build a synthetic TESS-like light curve with periodic transits."""
    rng = np.random.default_rng(rng_seed)
    n = int(baseline_days * 24 * 60 / cadence_min)
    t = np.arange(n) * cadence_min / (60 * 24)  # days
    flux = np.ones_like(t)
    duration_d = duration_hours / 24.0
    # Inject transits at every period
    t0 = 1.4
    for k in range(int(baseline_days / period) + 1):
        center = t0 + k * period
        if center > t[-1]:
            break
        dt = (t - center) / duration_d  # dimensionless
        if v_shape:
            # Pure V-shape: linear dip
            in_transit = np.abs(dt) <= 0.5
        else:
            # Trapezoid: flat bottom of width 0.4
            in_transit = np.abs(dt) <= 0.5
        depth = depth_ppm * 1e-6
        if v_shape:
            flux[in_transit] = 1.0 - depth * (1 - 2 * np.abs(dt[in_transit]))
        else:
            flat = np.abs(dt) <= 0.3
            flux[flat] = 1.0 - depth
            ramp = in_transit & ~flat
            flux[ramp] = 1.0 - depth * (0.5 - np.abs(dt[ramp])) / 0.2
    # Add noise
    flux += rng.normal(0, scatter_ppm * 1e-6, size=n)
    flux_err = np.full_like(flux, scatter_ppm * 1e-6)
    return LightCurve(time=t, flux=flux, flux_err=flux_err, quality=np.zeros_like(flux, dtype=np.int32), tic_id=999, sector=1)


@pytest.fixture
def trapezoid_lc() -> LightCurve:
    return _make_transit_lc(v_shape=False, rng_seed=42)


@pytest.fixture
def vshape_lc() -> LightCurve:
    return _make_transit_lc(v_shape=True, rng_seed=43)


@pytest.fixture
def flat_lc() -> LightCurve:
    rng = np.random.default_rng(7)
    t = np.linspace(0, 27, 20000)
    flux = 1.0 + rng.normal(0, 100e-6, size=t.size)
    flux_err = np.full_like(flux, 100e-6)
    return LightCurve(time=t, flux=flux, flux_err=flux_err, quality=np.zeros_like(flux, dtype=np.int32), tic_id=888, sector=1)
