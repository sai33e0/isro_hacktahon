"""Diagnostic plotting for the PS-7 pipeline.

Five-panel figure per detection:
  1. Raw light curve (with trend)
  2. Detrended light curve (with TLS period annotation)
  3. Periodogram (TLS power vs period)
  4. Phase-folded light curve with trapezoid overlay
  5. Classification probabilities (bar chart)
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import numpy as np

from ._logging import get_logger
from .data_loader import LightCurve
from .detrend import DetrendResult
from .period_search import PeriodResult
from .shape_fit import TrapezoidFit, trapezoid_model

log = get_logger(__name__)


def make_diagnostic_plot(
    lc: LightCurve,
    detrended: DetrendResult,
    period_result: PeriodResult,
    trap_fit: TrapezoidFit,
    features,
    classification: dict,
    out_path: Union[str, Path],
) -> Path:
    """Build the five-panel diagnostic figure and save to ``out_path``."""
    out_path = Path(out_path)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    (ax1, ax2), (ax3, ax4), (ax5, _) = axes

    # Panel 1: raw light curve + trend
    ax1.scatter(lc.time, lc.flux, s=1, c="k", alpha=0.4, label="raw")
    ax1.plot(detrended.time, detrended.trend, c="r", lw=1, label="trend")
    ax1.set_xlabel("Time (BTJD)")
    ax1.set_ylabel("Normalized flux")
    ax1.set_title(f"TIC {lc.tic_id}  sector {lc.sector}  — raw light curve")
    ax1.legend(loc="best", fontsize=8)

    # Panel 2: detrended
    ax2.scatter(detrended.time, detrended.flux, s=1, c="C0", alpha=0.4)
    ax2.axhline(1.0, c="k", lw=0.5, ls="--")
    ax2.set_xlabel("Time (BTJD)")
    ax2.set_ylabel("Detrended flux")
    ax2.set_title(
        f"Detrended — P = {period_result.period_days:.4f} d, "
        f"T_dur = {period_result.duration_hours:.2f} h"
    )

    # Panel 3: TLS periodogram (we have only the top result; show distribution if possible)
    ax3.plot([period_result.period_days], [period_result.power], "o", c="C3", label="best period")
    ax3.set_xscale("log")
    ax3.set_xlabel("Period (days, log scale)")
    ax3.set_ylabel("TLS power")
    ax3.set_title(f"TLS — power={period_result.power:.2f}, SDE={period_result.sde:.1f}")
    ax3.legend(loc="best", fontsize=8)

    # Panel 4: phase-folded with trapezoid overlay
    period = period_result.period_days
    t0 = period_result.t0_btjd
    duration_d = trap_fit.duration_hours / 24.0
    phase = ((detrended.time - t0 + 0.5 * period) % period) - 0.5 * period
    m = np.abs(phase) <= 1.5 * duration_d
    ax4.scatter(phase[m] / duration_d, detrended.flux[m], s=2, c="C0", alpha=0.5, label="data")
    grid = np.linspace(-1.5 * duration_d, 1.5 * duration_d, 500)
    trap = trapezoid_model(
        grid,
        depth=trap_fit.depth,
        t_center=0.0,
        duration=duration_d,
        ingress=trap_fit.ingress_hours / 24.0,
        baseline=trap_fit.baseline_flux,
    )
    ax4.plot(grid / duration_d, trap, c="C3", lw=2, label="trapezoid fit")
    ax4.axhline(trap_fit.baseline_flux, c="k", lw=0.5, ls="--")
    ax4.set_xlabel("Phase / duration")
    ax4.set_ylabel("Flux")
    ax4.set_title(
        f"Phase-folded — depth={trap_fit.depth * 1e6:.0f} ppm, "
        f"SNR={trap_fit.snr:.1f}"
    )
    ax4.legend(loc="best", fontsize=8)

    # Panel 5: classification
    probs = classification.get("probabilities", {})
    if probs:
        labels = list(probs.keys())
        vals = list(probs.values())
        ax5.barh(labels, vals, color="C2")
        ax5.set_xlim(0, 1)
        ax5.set_xlabel("Probability")
        ax5.set_title(
            f"Prediction: {classification.get('label', '?')} "
            f"({classification.get('confidence', 0):.2f})"
        )
        for i, v in enumerate(vals):
            ax5.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    log.info("Wrote diagnostic plot to %s", out_path)
    return out_path
