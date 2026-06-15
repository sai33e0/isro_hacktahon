"""Detrending routines for TESS light curves (wotan-based).

We default to a biweight filter with a transit-mask-in-passes approach:
1. Run a first-pass detrend to find a candidate period.
2. Mask in-transit points.
3. Re-run detrend with transit points excluded so the trend is not biased.

For most use cases a single pass with a window length ~3x the transit duration
gives a good result. We expose a function that handles both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._logging import get_logger
from .data_loader import LightCurve

log = get_logger(__name__)


@dataclass
class DetrendResult:
    """Output of detrending."""

    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    trend: np.ndarray  # the fitted trend
    method: str
    window_length: float
    mask_in_transit: np.ndarray  # boolean, True where the trend was masked during fit


def detrend(
    lc: LightCurve,
    method: str = "biweight",
    window_length: float = 0.5,
    mask: Optional[np.ndarray] = None,
    break_tolerance: float = 0.5,
) -> DetrendResult:
    """Run a wotan detrend on a cleaned light curve.

    Parameters
    ----------
    lc : LightCurve
        Input light curve (call ``lc.clean()`` first).
    method : str
        One of "biweight", "spline", "cosine", "median".
    window_length : float
        Window length in days. ~3x the longest transit you expect to keep.
    mask : Optional[np.ndarray]
        Boolean mask of points to *exclude* from the trend fit (e.g. in-transit).
    break_tolerance : float
        Maximum gap (days) to allow without breaking the trend into segments.
    """
    try:
        from wotan import flatten  # type: ignore
    except ImportError as e:
        raise ImportError(
            "wotan is required for detrending. Install with `pip install wotan`."
        ) from e

    if mask is None:
        mask = np.zeros(lc.time.size, dtype=bool)

    log.info("Detrending %s with method=%s, window=%.3f d", lc, method, window_length)
    flat, trend = flatten(
        lc.time,
        lc.flux,
        method=method,
        window_length=window_length,
        mask=mask,
        break_tolerance=break_tolerance,
        return_trend=True,
    )
    return DetrendResult(
        time=lc.time,
        flux=np.asarray(flat, dtype=np.float64),
        flux_err=lc.flux_err,
        trend=np.asarray(trend, dtype=np.float64),
        method=method,
        window_length=window_length,
        mask_in_transit=mask,
    )


def two_pass_detrend(
    lc: LightCurve,
    candidate_period: Optional[float] = None,
    candidate_duration_hours: float = 3.0,
    method: str = "biweight",
    window_length: float = 0.5,
) -> DetrendResult:
    """Two-pass detrending: detrend once, find period, mask transits, detrend again.

    If ``candidate_period`` is given we mask in-transit points and re-detrend.
    Otherwise we run a single detrend pass with no transit mask.
    """
    first = detrend(lc, method=method, window_length=window_length)
    if candidate_period is None:
        return first
    duration_d = candidate_duration_hours / 24.0
    t0 = _guess_t0(first.time, first.flux, candidate_period, duration_d)
    in_transit = _transit_mask(first.time, candidate_period, t0, duration_d * 1.5)
    log.info("Re-detrending with %d in-transit points masked", int(in_transit.sum()))
    return detrend(lc, method=method, window_length=window_length, mask=in_transit)


def _transit_mask(
    time: np.ndarray, period: float, t0: float, duration: float
) -> np.ndarray:
    """Boolean mask: True at points within +/- duration/2 of any transit center."""
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    return np.abs(phase) <= 0.5 * duration


def _guess_t0(
    time: np.ndarray, flux: np.ndarray, period: float, duration: float
) -> float:
    """Rough transit-center estimate: phase-fold and find the lowest point."""
    phase = ((time - time[0]) % period) / period
    nbins = 200
    bins = np.linspace(0, 1, nbins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    idx = np.digitize(phase, bins) - 1
    idx = np.clip(idx, 0, nbins - 1)
    binned_flux = np.array([flux[idx == i].mean() if (idx == i).any() else np.nan for i in range(nbins)])
    binned_flux = np.where(np.isfinite(binned_flux), binned_flux, np.nanmedian(flux))
    lowest = np.nanargmin(binned_flux)
    phase_at_min = bin_centers[lowest]
    return float(time[0] + phase_at_min * period)
