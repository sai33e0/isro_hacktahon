"""End-to-end detection + classification pipeline.

Pipeline:
  1. load light curve
  2. detrend (wotan)
  3. find period (TLS, BLS fallback)
  4. fit trapezoid
  5. extract features
  6. classify (XGBoost + CNN ensemble)
  7. emit JSON report
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Union

import numpy as np

from ._logging import get_logger
from .classifier_cnn import CNNClassifier, FoldedSample, fold_to_fixed_length
from .classifier_ensemble import EnsemblePrediction, HybridEnsemble
from .classifier_sklearn import XGBoostClassifier
from .data_loader import LightCurve, from_fits, from_tic
from .detrend import DetrendResult, detrend, two_pass_detrend
from .features import FeatureVector, extract_features
from .period_search import PeriodResult, run_tls
from .shape_fit import TrapezoidFit, fit_trapezoid

log = get_logger(__name__)


@dataclass
class PipelineResult:
    """Complete output of running the pipeline on a single light curve."""

    tic_id: int
    sector: Optional[int]
    detrend: dict
    period_search: dict
    trapezoid_fit: dict
    features: dict
    classification: dict
    plots: list  # paths to PNG files
    sigma: float

    def to_json_dict(self) -> dict:
        return {
            "tic_id": self.tic_id,
            "sector": self.sector,
            "label": self.classification["label"],
            "confidence": self.classification["confidence"],
            "probabilities": self.classification["probabilities"],
            "period_days": self.period_search["period_days"],
            "depth_ppm": self.trapezoid_fit["depth_ppm"],
            "depth_ppm_err": self.trapezoid_fit["depth_ppm_err"],
            "duration_hours": self.trapezoid_fit["duration_hours"],
            "duration_hours_err": self.trapezoid_fit["duration_hours_err"],
            "ingress_hours": self.trapezoid_fit["ingress_hours"],
            "snr": self.trapezoid_fit["snr"],
            "tls_snr": self.period_search["snr"],
            "tls_sde": self.period_search["sde"],
            "sigma": self.sigma,
            "plots": self.plots,
        }


class Pipeline:
    """High-level pipeline runner."""

    def __init__(
        self,
        ensemble: Optional[HybridEnsemble] = None,
        detrend_method: str = "biweight",
        detrend_window_days: float = 0.5,
    ):
        self.ensemble = ensemble
        self.detrend_method = detrend_method
        self.detrend_window_days = detrend_window_days

    def run(
        self,
        lc: LightCurve,
        make_plots: bool = True,
        plot_dir: Optional[Union[str, Path]] = None,
        use_two_pass: bool = True,
    ) -> PipelineResult:
        lc_clean = lc.clean()
        if lc_clean.n_points < 50:
            raise ValueError(f"Light curve has only {lc_clean.n_points} good points; need at least 50")

        # Step 1: detrend (first pass)
        log.info("[1/5] Detrending")
        detrended_first = detrend(lc_clean, method=self.detrend_method, window_length=self.detrend_window_days)

        # Step 2: period search
        log.info("[2/5] Period search")
        period_result = run_tls(detrended_first)

        # Optional two-pass detrend with transit mask
        if use_two_pass and period_result.converged:
            log.info("[1b/5] Re-detrending with transit mask")
            detrended = two_pass_detrend(
                lc_clean,
                candidate_period=period_result.period_days,
                candidate_duration_hours=period_result.duration_hours,
                method=self.detrend_method,
                window_length=self.detrend_window_days,
            )
        else:
            detrended = detrended_first

        # Step 3: trapezoid fit
        log.info("[3/5] Trapezoid fit")
        trap_fit = fit_trapezoid(
            detrended,
            period=period_result.period_days,
            t0=period_result.t0_btjd,
            duration_hours_guess=period_result.duration_hours,
        )

        # Step 4: features
        log.info("[4/5] Feature extraction")
        features = extract_features(detrended, period_result, trap_fit)

        # Step 5: classify
        log.info("[5/5] Classification")
        classification = {"label": "unknown", "confidence": 0.0, "probabilities": {}}
        folded: Optional[FoldedSample] = None
        if self.ensemble is not None:
            folded = fold_to_fixed_length(
                detrended.time,
                detrended.flux,
                period=period_result.period_days,
                t0=period_result.t0_btjd,
                duration_hours=trap_fit.duration_hours,
            )
            ens_pred = self.ensemble.predict(features, folded=folded)
            classification = {
                "label": ens_pred.label,
                "confidence": ens_pred.confidence,
                "probabilities": ens_pred.probabilities,
                "xgb_label": ens_pred.xgb_label,
                "xgb_confidence": ens_pred.xgb_confidence,
                "cnn_label": ens_pred.cnn_label,
                "cnn_confidence": ens_pred.cnn_confidence,
            }

        # Compute a sigma-equivalent significance from TLS SDE and trap fit SNR
        sigma = float(np.sqrt(max(period_result.sde, 0.0) ** 2 + max(trap_fit.snr, 0.0) ** 2))

        plots: list = []
        if make_plots:
            try:
                from .plot import make_diagnostic_plot
                if plot_dir is None:
                    plot_dir = Path("plots")
                plot_dir = Path(plot_dir)
                plot_dir.mkdir(parents=True, exist_ok=True)
                out = plot_dir / f"tic{lc_clean.tic_id}_sector{lc_clean.sector}_diagnostic.png"
                make_diagnostic_plot(
                    lc_clean, detrended, period_result, trap_fit, features, classification, out
                )
                plots.append(str(out))
            except Exception as exc:  # noqa: BLE001
                log.warning("Plotting failed: %s", exc)

        return PipelineResult(
            tic_id=lc_clean.tic_id,
            sector=lc_clean.sector,
            detrend={"method": detrended.method, "window_days": detrended.window_length},
            period_search=period_result.to_dict(),
            trapezoid_fit=trap_fit.to_dict(),
            features=features.features,
            classification=classification,
            plots=plots,
            sigma=sigma,
        )


def run_pipeline(
    tic_id: Optional[int] = None,
    fits_path: Optional[Union[str, Path]] = None,
    sector: Optional[int] = None,
    xgb_model: Optional[Union[str, Path]] = None,
    cnn_model: Optional[Union[str, Path]] = None,
    plot_dir: Optional[Union[str, Path]] = None,
) -> PipelineResult:
    """Convenience function: build a pipeline from a TIC ID or FITS path."""
    if (tic_id is None) == (fits_path is None):
        raise ValueError("Provide exactly one of tic_id or fits_path")

    if tic_id is not None:
        lc = from_tic(tic_id, sector=sector)
    else:
        lc = from_fits(fits_path)  # type: ignore[arg-type]

    ensemble: Optional[HybridEnsemble] = None
    if xgb_model is not None:
        xgb = XGBoostClassifier.load(xgb_model)
        cnn = CNNClassifier.load(cnn_model) if cnn_model is not None else None
        ensemble = HybridEnsemble(xgb=xgb, cnn=cnn)

    pipe = Pipeline(ensemble=ensemble)
    return pipe.run(lc, plot_dir=plot_dir)
