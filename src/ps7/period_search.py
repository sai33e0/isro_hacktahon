"""Period search using Transit Least Squares (TLS) and a Box Least Squares fallback."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._logging import get_logger
from .detrend import DetrendResult

log = get_logger(__name__)


@dataclass
class PeriodResult:
    """Result of a period search."""

    period_days: float
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr: float
    power: float
    sde: float
    false_alarm_probability: float
    method: str
    converged: bool

    def to_dict(self) -> dict:
        return {
            "period_days": self.period_days,
            "t0_btjd": self.t0_btjd,
            "duration_hours": self.duration_hours,
            "depth_ppm": self.depth_ppm,
            "snr": self.snr,
            "power": self.power,
            "sde": self.sde,
            "false_alarm_probability": self.false_alarm_probability,
            "method": self.method,
            "converged": self.converged,
        }


def run_tls(
    detrended: DetrendResult,
    period_min: float = 0.5,
    period_max: float = 30.0,
    duration_min_hours: float = 0.5,
    duration_max_hours: float = 12.0,
    oversample_factor: int = 3,
) -> PeriodResult:
    """Run Transit Least Squares on a detrended light curve.

    Falls back to Box Least Squares if TLS is not installed or fails.
    """
    try:
        from transitleastsquares import transitleastsquares  # type: ignore
    except ImportError:
        log.warning("transitleastsquares not installed; using BLS fallback")
        return _run_bls(detrended, period_min, period_max, duration_min_hours, duration_max_hours)

    log.info(
        "TLS: period=[%.2f, %.2f] d, duration=[%.2f, %.2f] h",
        period_min, period_max, duration_min_hours, duration_max_hours,
    )
    tls = transitleastsquares(
        detrended.time,
        detrended.flux,
        detrended.flux_err,
    )
    try:
       result = tls.power(
    period_min=period_min,
    period_max=period_max,
)
        
    except Exception as exc:  # noqa: BLE001
        log.error("TLS failed: %s; falling back to BLS", exc)
        return _run_bls(detrended, period_min, period_max, duration_min_hours, duration_max_hours)

    return PeriodResult(
        period_days=float(result.period),
        t0_btjd=float(result.t0),
        duration_hours=float(result.duration) * 24.0,
        depth_ppm=float(result.depth) * 1e6,
        snr=float(result.snr),
        power=float(result.power),
        sde=float(result.power) / max(np.std(result.power), 1e-9),
        false_alarm_probability=float(getattr(result, "FAP", np.nan)),
        method="TLS",
        converged=True,
    )


def _run_bls(
    detrended: DetrendResult,
    period_min: float = 0.5,
    period_max: float = 30.0,
    duration_min_hours: float = 0.5,
    duration_max_hours: float = 12.0,
) -> PeriodResult:
    """Fallback Box Least Squares using astropy."""
    from astropy.timeseries import BoxLeastSquares  # type: ignore

    log.info("BLS fallback: period=[%.2f, %.2f] d", period_min, period_max)
    bls = BoxLeastSquares(detrended.time, detrended.flux, dy=detrended.flux_err)
    periods = np.linspace(period_min, period_max, 20000)
    durations = np.linspace(duration_min_hours / 24.0, duration_max_hours / 24.0, 10)
    res = bls.power(periods, durations)
    best = np.argmax(res.power)
    period = float(res.period[best])
    t0 = float(res.transit_time[best])
    duration_d = float(res.duration[best])
    depth = float(res.depth[best])
    sde = (res.power[best] - np.median(res.power)) / max(np.std(res.power), 1e-9)
    return PeriodResult(
        period_days=period,
        t0_btjd=t0,
        duration_hours=duration_d * 24.0,
        depth_ppm=depth * 1e6,
        snr=sde,
        power=float(res.power[best]),
        sde=float(sde),
        false_alarm_probability=float(np.nan),
        method="BLS",
        converged=True,
    )


def run_bls(
    detrended: DetrendResult,
    period_min: float = 0.5,
    period_max: float = 30.0,
    duration_min_hours: float = 0.5,
    duration_max_hours: float = 12.0,
) -> PeriodResult:
    """Public BLS entry point."""
    return _run_bls(detrended, period_min, period_max, duration_min_hours, duration_max_hours)
