"""Hand-crafted features for the classical (XGBoost) classifier.

The feature vector combines:
  - Trapezoid fit parameters (depth, duration, ingress, baseline, snr, redchi2)
  - Shape discriminators (V-shape vs U-shape, secondary eclipse depth, odd/even delta)
  - Period-search statistics (TLS SNR, SDE, false-alarm probability)
  - Per-point statistics (CDPP, scatter, duty cycle)

All features are computed from a single (detrended, period-known) light curve.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

import numpy as np

from ._logging import get_logger
from .detrend import DetrendResult
from .period_search import PeriodResult
from .shape_fit import TrapezoidFit

log = get_logger(__name__)

# Canonical feature column order — must match the training-time schema
FEATURE_COLUMNS: List[str] = [
    # Trapezoid fit
    "depth_ppm",
    "duration_hours",
    "ingress_hours",
    "ingress_over_duration",
    "baseline_flux",
    "trap_snr",
    "trap_redchi2",
    # Shape
    "v_shape_score",
    "secondary_depth_ppm",
    "secondary_to_primary_ratio",
    "odd_even_depth_diff_ppm",
    # Period search
    "period_days",
    "log_period_days",
    "tls_snr",
    "tls_sde",
    "tls_power",
    "tls_fap",
    "n_transits_observed",
    # Light-curve stats
    "cdpp_ppm",
    "flux_scatter_ppm",
    "baseline_days",
    "duty_cycle",
    "n_points",
]


@dataclass
class FeatureVector:
    """Numeric feature vector plus labels for training."""

    features: dict
    label: str = ""

    def to_array(self) -> np.ndarray:
        return np.array([self.features[c] for c in FEATURE_COLUMNS], dtype=np.float64)

    @staticmethod
    def columns() -> List[str]:
        return list(FEATURE_COLUMNS)


def extract_features(
    detrended: DetrendResult,
    period_result: PeriodResult,
    trap_fit: TrapezoidFit,
) -> FeatureVector:
    """Compute the full feature vector from a single detection."""
    t = detrended.time
    flux = detrended.flux
    period = period_result.period_days
    duration_d = trap_fit.duration_hours / 24.0

    # Phase-fold
    phase = ((t - period_result.t0_btjd + 0.5 * period) % period) - 0.5 * period
    in_primary = np.abs(phase) <= 0.5 * duration_d
    in_secondary = np.abs(phase - 0.5 * period) <= 0.5 * duration_d

    # Shape score: ratio of ingress to total duration; a perfect U-shape has
    # ingress ~= 0, a pure V-shape has ingress ~= 0.5 * duration. The feature is
    # the trapezoid's measured ingress / total duration.
    ingress_over_duration = trap_fit.ingress_hours / max(trap_fit.duration_hours, 1e-6)

    # V-shape score: 1 means pure V, 0 means pure U. Use a heuristic that
    # compares flux at the bottom-third of the transit to the predicted flat bottom.
    v_shape_score = _v_shape_metric(phase, flux, period_result.t0_btjd, period, duration_d)

    # Secondary depth
    primary_flux = np.median(flux[in_primary]) if in_primary.any() else np.nan
    secondary_flux = np.median(flux[in_secondary]) if in_secondary.any() else np.nan
    out_of_transit = (~in_primary) & (~in_secondary)
    oot_flux = np.median(flux[out_of_transit]) if out_of_transit.any() else 1.0
    primary_depth_ppm = (oot_flux - primary_flux) * 1e6 if np.isfinite(primary_flux) else 0.0
    secondary_depth_ppm = (oot_flux - secondary_flux) * 1e6 if np.isfinite(secondary_flux) else 0.0
    sec_to_prim = secondary_depth_ppm / max(primary_depth_ppm, 1e-6)

    # Odd/even depth difference
    odd_mask = in_primary & ((np.floor((t - period_result.t0_btjd) / period).astype(int) % 2) == 0)
    even_mask = in_primary & ((np.floor((t - period_result.t0_btjd) / period).astype(int) % 2) == 1)
    odd_depth = (oot_flux - np.median(flux[odd_mask])) * 1e6 if odd_mask.any() else 0.0
    even_depth = (oot_flux - np.median(flux[even_mask])) * 1e6 if even_mask.any() else 0.0
    odd_even_diff = abs(odd_depth - even_depth)

    # Light-curve stats
    cdpp_ppm = _estimate_cdpp(flux, detrended.flux_err)
    flux_scatter_ppm = float(np.nanstd(flux) * 1e6)
    baseline_days = float(t.max() - t.min())
    n_transits = int(np.floor(baseline_days / period))
    duty_cycle = duration_d / period

    feats = {
        "depth_ppm": trap_fit.depth * 1e6,
        "duration_hours": trap_fit.duration_hours,
        "ingress_hours": trap_fit.ingress_hours,
        "ingress_over_duration": ingress_over_duration,
        "baseline_flux": trap_fit.baseline_flux,
        "trap_snr": trap_fit.snr,
        "trap_redchi2": trap_fit.redchi2,
        "v_shape_score": v_shape_score,
        "secondary_depth_ppm": secondary_depth_ppm,
        "secondary_to_primary_ratio": sec_to_prim,
        "odd_even_depth_diff_ppm": odd_even_diff,
        "period_days": period,
        "log_period_days": float(np.log10(period)),
        "tls_snr": period_result.snr,
        "tls_sde": period_result.sde,
        "tls_power": period_result.power,
        "tls_fap": period_result.false_alarm_probability if np.isfinite(period_result.false_alarm_probability) else -1.0,
        "n_transits_observed": n_transits,
        "cdpp_ppm": cdpp_ppm,
        "flux_scatter_ppm": flux_scatter_ppm,
        "baseline_days": baseline_days,
        "duty_cycle": duty_cycle,
        "n_points": detrended.time.size,
    }
    # Sanitize: replace NaN/inf with finite placeholders
    feats = {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}
    return FeatureVector(features=feats)


def _v_shape_metric(
    phase: np.ndarray,
    flux: np.ndarray,
    t0: float,
    period: float,
    duration: float,
) -> float:
    """Return a score in [0, 1]: 0 = pure U-shape, 1 = pure V-shape.

    Heuristic: compare the median flux in the central third of the transit
    window to the median flux in the outer thirds. A V-shape has the central
    flux noticeably *deeper* (smaller) than the ramp portions; a U-shape has
    the center equal to the edges (flat bottom).
    """
    in_transit = np.abs(phase) <= 0.5 * duration
    if not in_transit.any() or duration <= 0:
        return 0.0
    rel_phase = phase[in_transit] / (0.5 * duration)  # -1 .. +1
    f = flux[in_transit]
    center_mask = np.abs(rel_phase) <= 0.3
    edge_mask = np.abs(rel_phase) > 0.3
    if not (center_mask.any() and edge_mask.any()):
        return 0.0
    f_center = np.median(f[center_mask])
    f_edge = np.median(f[edge_mask])
    if f_edge <= 0:
        return 0.0
    # V-shape: center is deeper than edge, so f_center < f_edge
    # U-shape: center equals edge, so difference ~ 0
    diff_ppm = max(0.0, (f_edge - f_center) * 1e6)
    # Empirical scaling: 1500 ppm difference (Earth-Sun analog on a solar-type star)
    # yields a score near 1.0
    return float(np.clip(diff_ppm / 1500.0, 0.0, 1.0))


def _estimate_cdpp(flux: np.ndarray, flux_err: np.ndarray, window_hours: float = 6.0) -> float:
    """Rough CDPP-like scatter metric in ppm over a 6-hour moving window."""
    if flux.size < 5:
        return 0.0
    win = max(3, int(window_hours * 48))  # assume 30-min cadence -> 12 per hour
    if flux.size < win:
        return float(np.nanstd(flux) * 1e6)
    # Use the median of rolling stds
    rolling = np.lib.stride_tricks.sliding_window_view(flux, win)
    stds = np.nanstd(rolling, axis=-1) * 1e6
    return float(np.median(stds))
