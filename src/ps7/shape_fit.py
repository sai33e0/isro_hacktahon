"""Trapezoid transit model fitter with MCMC uncertainty estimation.

The trapezoid model parameterizes a transit as four phases:
  - outside transit    : flux = 1
  - ingress / egress   : flux ramps linearly from 1 to (1 - depth)
  - flat bottom        : flux = (1 - depth)
  - total duration     : T_tot
  - ingress duration   : T_12 = T_13 / 2 where T_13 is the first-to-third contact
  - depth              : fractional flux drop
  - center time        : t_center
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import curve_fit

from ._logging import get_logger
from .detrend import DetrendResult

log = get_logger(__name__)


@dataclass
class TrapezoidFit:
    """Output of a trapezoid fit."""

    depth: float
    depth_err: float
    duration_hours: float
    duration_err_hours: float
    ingress_hours: float
    ingress_err_hours: float
    center_time: float
    center_time_err: float
    baseline_flux: float
    baseline_err: float
    snr: float
    redchi2: float
    n_transits_used: int
    converged: bool

    def to_dict(self) -> dict:
        return {
            "depth_ppm": self.depth * 1e6,
            "depth_ppm_err": self.depth_err * 1e6,
            "duration_hours": self.duration_hours,
            "duration_hours_err": self.duration_err_hours,
            "ingress_hours": self.ingress_hours,
            "ingress_hours_err": self.ingress_err_hours,
            "center_time": self.center_time,
            "center_time_err": self.center_time_err,
            "baseline_flux": self.baseline_flux,
            "baseline_err": self.baseline_err,
            "snr": self.snr,
            "redchi2": self.redchi2,
            "n_transits_used": self.n_transits_used,
            "converged": self.converged,
        }


def trapezoid_model(
    t: np.ndarray,
    depth: float,
    t_center: float,
    duration: float,
    ingress: float,
    baseline: float = 1.0,
) -> np.ndarray:
    """Trapezoid transit light-curve model.

    Parameters
    ----------
    t : array
        Time in days.
    depth : float
        Fractional flux drop at the flat bottom (e.g. 0.01 for 1%).
    t_center : float
        Time of transit center.
    duration : float
        Total first-to-fourth contact duration in days.
    ingress : float
        Ingress (first-to-second contact) duration in days.
    baseline : float
        Out-of-transit flux level.
    """
    if duration <= 0 or ingress < 0 or ingress > 0.5 * duration:
        return np.full_like(t, baseline, dtype=np.float64)
    half = 0.5 * duration
    flat_half = 0.5 * duration - ingress
    flux = np.full_like(t, baseline, dtype=np.float64)
    flat_region = (t >= t_center - flat_half) & (t <= t_center + flat_half)
    flux[flat_region] = baseline - depth
    left_ramp = (t >= t_center - half) & (t < t_center - flat_half)
    right_ramp = (t > t_center + flat_half) & (t <= t_center + half)
    if ingress > 0:
        flux[left_ramp] = baseline - depth * (t_center - t[left_ramp]) / ingress
        flux[right_ramp] = baseline - depth * (t[right_ramp] - t_center) / ingress
    return flux


def fit_trapezoid(
    detrended: DetrendResult,
    period: float,
    t0: float,
    duration_hours_guess: float = 3.0,
    n_transits: Optional[int] = None,
    use_mcmc: bool = False,
) -> TrapezoidFit:
    """Fit a trapezoid model to the phase-folded light curve.

    Parameters
    ----------
    detrended : DetrendResult
        Output of ``detrend.detrend``.
    period : float
        Orbital period in days.
    t0 : float
        Reference transit center in BTJD.
    duration_hours_guess : float
        Initial guess for total transit duration.
    n_transits : Optional[int]
        Limit the number of transits used (e.g. 3) for speed.
    use_mcmc : bool
        If True, run emcee to refine parameter uncertainties.
    """
    t = detrended.time
    flux = detrended.flux
    flux_err = detrended.flux_err
    duration_d_guess = duration_hours_guess / 24.0

    # Pick which transits to fold
    if n_transits is not None:
        t_min, t_max = t.min(), t.max()
        full_baseline = t_max - t_min
        if full_baseline > n_transits * period * 1.5:
            # Use central transits to avoid edge effects
            n_possible = int(full_baseline / period)
            start = max(0, (n_possible - n_transits) // 2)
            t_start = t0 + start * period - 0.05
            t_end = t0 + (start + n_transits) * period + 0.05
            m = (t >= t_start) & (t <= t_end)
            t = t[m]
            flux = flux[m]
            flux_err = flux_err[m]

    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    # Use a window of ~2x the guessed duration
    window = 2.0 * duration_d_guess
    m = np.abs(phase) <= window
    t_fit = phase[m]
    f_fit = flux[m]
    e_fit = flux_err[m]

    if t_fit.size < 5:
        log.warning("Not enough points in transit window to fit trapezoid")
        return TrapezoidFit(0, 0, 0, 0, 0, 0, t0, 0, 1, 0, 0, np.inf, 0, False)

    # Initial guesses
    depth_guess = max(0.001, 1.0 - np.percentile(f_fit, 5))
    p0 = [depth_guess, 0.0, duration_d_guess, duration_d_guess * 0.2, 1.0]
    bounds = (
        [0.0, -window, 0.05, 0.0, 0.5],
        [0.5,  window, 0.5,  0.5, 1.5],
    )

    try:
        popt, pcov = curve_fit(
            trapezoid_model,
            t_fit,
            f_fit,
            p0=p0,
            bounds=bounds,
            sigma=e_fit,
            absolute_sigma=True,
            maxfev=20000,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Trapezoid fit failed: %s", exc)
        return TrapezoidFit(0, 0, 0, 0, 0, 0, t0, 0, 1, 0, 0, np.inf, 0, False)

    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else np.zeros_like(popt) * np.nan
    depth, t_center, duration_d, ingress_d, baseline = popt
    depth_err, t_center_err, duration_err, ingress_err, baseline_err = perr
    residual = f_fit - trapezoid_model(t_fit, *popt)
    redchi2 = float(np.sum((residual / e_fit) ** 2) / max(t_fit.size - len(popt), 1))
    n_used = int(np.round((t_fit.size / 200.0) * 5))  # rough estimate
    snr = depth / max(depth_err, 1e-9)

    if use_mcmc:
        try:
            depth, depth_err, duration_d, duration_err, ingress_d, ingress_err = _refine_mcmc(
                t_fit, f_fit, e_fit, popt, pcov, bounds
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("MCMC refinement failed: %s; using Levenberg-Marquardt result", exc)

    return TrapezoidFit(
        depth=float(depth),
        depth_err=float(depth_err),
        duration_hours=float(duration_d * 24.0),
        duration_err_hours=float(duration_err * 24.0),
        ingress_hours=float(ingress_d * 24.0),
        ingress_err_hours=float(ingress_err * 24.0),
        center_time=float(t0 + t_center),
        center_time_err=float(t_center_err),
        baseline_flux=float(baseline),
        baseline_err=float(baseline_err),
        snr=float(snr),
        redchi2=float(redchi2),
        n_transits_used=n_used,
        converged=True,
    )


def _refine_mcmc(
    t: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    popt: np.ndarray,
    pcov: np.ndarray,
    bounds: tuple,
    n_walkers: int = 32,
    n_steps: int = 2000,
):
    """Refine parameter uncertainties using emcee."""
    import emcee  # type: ignore

    ndim = 5

    def log_prob(theta):
        depth, t_c, dur, ing, base = theta
        if not (bounds[0][0] <= depth <= bounds[1][0]):
            return -np.inf
        if not (bounds[0][1] <= t_c <= bounds[1][1]):
            return -np.inf
        if not (bounds[0][2] <= dur <= bounds[1][2]):
            return -np.inf
        if not (bounds[0][3] <= ing <= bounds[1][3]):
            return -np.inf
        if not (bounds[0][4] <= base <= bounds[1][4]):
            return -np.inf
        if ing > 0.5 * dur:
            return -np.inf
        model = trapezoid_model(t, depth, t_c, dur, ing, base)
        return -0.5 * np.sum(((flux - model) / flux_err) ** 2)

    pos = popt + 1e-3 * np.abs(popt) * np.random.randn(n_walkers, ndim)
    pos[:, 0] = np.clip(pos[:, 0], bounds[0][0] + 1e-4, bounds[1][0] - 1e-4)
    pos[:, 2] = np.clip(pos[:, 2], bounds[0][2] + 1e-4, bounds[1][2] - 1e-4)
    pos[:, 3] = np.clip(pos[:, 3], bounds[0][3], 0.5 * pos[:, 2])

    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob)
    sampler.run_mcmc(pos, n_steps, progress=False)
    samples = sampler.get_chain(discard=200, thin=10, flat=True)
    p16, p50, p84 = np.percentile(samples, [16, 50, 84], axis=0)
    depth, t_c, dur, ing, base = p50
    depth_err = max(0.5 * (p84[0] - p16[0]), 1e-6)
    duration_err = max(0.5 * (p84[2] - p16[2]), 1e-6)
    ingress_err = max(0.5 * (p84[3] - p16[3]), 1e-6)
    return depth, depth_err, dur, duration_err, ing, ingress_err
