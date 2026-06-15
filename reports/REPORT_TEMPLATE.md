# PS-7: AI-Driven Exoplanet Transit Detection — Report Template

*ISRO Bharatiya Antriksh Hackathon 2026 — Problem Statement 7*
*3-page limit. Replace all ``[brackets]`` with team-specific content.*

---

## 1. Methodology

### 1.1 Pipeline overview

The pipeline ingests a TESS light curve (PDCSAP flux, 2-min or 20-s cadence)
and runs the following five steps in sequence:

1. **Detrending** — `wotan` biweight filter with a window length of
   `~3 × T_dur` to remove satellite-pointing ramps and detector systematics.
   When a candidate period is available from step 2 we re-run detrending with
   in-transit points masked to prevent self-subtraction of the transit signal.
2. **Period search** — `transitleastsquares` (TLS) over periods 0.5 – 30 days,
   with a `BoxLeastSquares` fallback if TLS is unavailable. We report the
   best-fit period `P`, epoch `t_0`, transit duration `T_dur`, depth
   (in ppm), TLS SNR, SDE, and false-alarm probability.
3. **Shape characterization** — A trapezoid model (depth, duration, ingress,
   center time, baseline) is fit to the phase-folded light curve using
   `scipy.optimize.curve_fit`. Uncertainties are refined with `emcee` MCMC.
4. **Classification** — Hybrid ensemble of:
   - **XGBoost** on 23 hand-crafted features (depth, duration, V/U-shape score,
     secondary-to-primary depth ratio, odd/even depth difference, TLS power,
     CDPP, etc.).
   - **1D CNN** ingesting the phase-folded, binned-to-1024 light curve plus a
     validity mask.
   - Final prediction = weighted soft-vote (`w_xgb = 0.5, w_cnn = 0.5` by default).
5. **Reporting** — JSON output matching the ISRO PS-7 schema
   (`label`, `confidence`, `period_days`, `depth_ppm`, `duration_hours`,
   `snr`, `sigma`) plus a five-panel diagnostic plot.

### 1.2 Libraries used

| Stage | Library |
| --- | --- |
| Data ingestion | `lightkurve`, `astropy.io.fits` |
| Detrending | `wotan` |
| Period search | `transitleastsquares`, `astropy.timeseries.BoxLeastSquares` |
| Shape fit | `scipy.optimize.curve_fit`, `emcee` |
| Classical classifier | `xgboost`, `scikit-learn` |
| Deep classifier | `torch` (1D CNN) |
| Visualization | `matplotlib` |

---

## 2. Assumptions

- The host star is on a stable (or short-term) photometric baseline; long-term
  variability is not modeled beyond the detrending step.
- Transits are well-approximated by a trapezoid in the phase-folded light curve.
  Limb-darkening is not explicitly modeled.
- The TIC ID list provided by ISRO is assumed authoritative; we do not
  cross-match against other catalogs.
- Aperiodic variability (eclipses of EBs, instrumental spikes) is treated as a
  *classifiable* signal, not as a failure mode of the pipeline.
- V-shape vs U-shape discrimination relies on the ratio of ingress duration
  to total duration plus a flux-curvature heuristic (see `features.py`).
- The 4-class label set — `planet_candidate`, `eclipsing_binary`,
  `grazing_transit`, `instrumental_artifact` — matches the ISRO evaluation rubric.

---

## 3. Uncertainties

- **Period uncertainty** — TLS reports a 1σ period from its periodogram grid;
  we propagate this into the JSON output.
- **Depth / duration uncertainty** — MCMC-derived 16th–84th percentile spread
  on the trapezoid parameters. Reported as `_err` fields in the JSON.
- **Significance (sigma)** — Combined quadrature of TLS SDE and trapezoid
  SNR: `sigma = sqrt(SDE² + SNR²)`. Reported alongside SNR and p-value.
- **Classification confidence** — Posterior class probability from the
  soft-vote ensemble. Threshold for "confident detection" default = 0.7.
- **Bootstrap of feature distributions** — During evaluation we report
  median ± MAD per class so the recovered parameter distributions can be
  compared across classes.

---

## 4. Expected performance

On a held-out 15% stratified split of the curated training set (known
exoplanets, eclipsing binaries, grazing transits, instrumental artifacts):

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| `planet_candidate` | [fill] | [fill] | [fill] |
| `eclipsing_binary` | [fill] | [fill] | [fill] |
| `grazing_transit` | [fill] | [fill] | [fill] |
| `instrumental_artifact` | [fill] | [fill] | [fill] |

Overall accuracy: `[fill]`.

Parameter recovery (median absolute deviation):

| Parameter | planet | EB | grazing |
| --- | --- | --- | --- |
| Period (d) | [fill] | [fill] | [fill] |
| Depth (ppm) | [fill] | [fill] | [fill] |
| Duration (h) | [fill] | [fill] | [fill] |

---

## 5. How to reproduce

```bash
git clone <repo>
cd ps7-exoplanet
pip install -e ".[dev]"

# Train classifiers on the curated dataset
ps7-train --features data/processed/train_features.csv \
          --labels  data/processed/train_labels.csv \
          --model-out models/xgb.joblib
ps7-train --cnn --samples data/processed/train_samples.npz \
          --cnn-labels data/processed/train_cnn_labels.npy \
          --model-out models/cnn.pt

# Evaluate on held-out test set
ps7-eval --features data/processed/test_features.csv \
         --labels  data/processed/test_labels.csv \
         --xgb-model models/xgb.joblib \
         --out eval_report.json

# Run on a single TIC ID
ps7-pipeline --tic 307210830 --sector 1 \
             --xgb-model models/xgb.joblib --cnn-model models/cnn.pt \
             --out results/tic307210830.json
```
