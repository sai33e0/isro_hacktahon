# PS-7: AI-Driven Exoplanet Transit Detection

**ISRO Bharatiya Antriksh Hackathon 2026 — Problem Statement 7**

A full Python pipeline that takes a noisy TESS light curve, finds periodic dips,
measures their shape, classifies what produced them (transiting planet,
eclipsing binary, grazing transit, instrumental artifact), and reports
period, depth, duration, SNR, and a confidence score.

## Pipeline Overview

```
TESS FITS / TIC ID
        |
        v
+--------------------+
|  1. Detrend        |  wotan (biweight / spline)
+--------------------+
        |
        v
+--------------------+
|  2. Period search  |  transitleastsquares
+--------------------+
        |
        v
+--------------------+
|  3. Shape fit      |  trapezoid model + MCMC uncertainties
+--------------------+
        |
        v
+--------------------+
|  4. Features       |  depth, duration, V/U shape, secondary,
|                    |  odd/even delta, TLS power, SNR
+--------------------+
        |
        v
+--------------------+
|  5. Classify       |  XGBoost (classical) + 1D CNN (phase-folded)
|                    |  -> ensemble soft-vote
+--------------------+
        |
        v
JSON: {label, confidence, period_days, depth_ppm, duration_hours, snr, sigma}
+ plots
```

## Installation

```bash
git clone <repo>
cd ps7-exoplanet
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick start

Run the pipeline on a single TESS light curve:

```bash
ps7-pipeline --tic 307210830 --sector 1 --out results/tic307210830.json
```

Or on a FITS file directly:

```bash
ps7-pipeline --fits path/to/lightcurve.fits --out results/run.json
```

## Training the classifier

```bash
ps7-train --features data/processed/features.csv --labels data/processed/labels.csv --model-out models/xgb.joblib
ps7-train --cnn --features-dir data/processed/folded/ --model-out models/cnn.pt
```

## Project layout

```
ps7-exoplanet/
├── src/ps7/              # package source
│   ├── data_loader.py    # load FITS / lightkurve
│   ├── detrend.py        # wotan detrending
│   ├── period_search.py  # TLS
│   ├── shape_fit.py      # trapezoid + MCMC
│   ├── features.py       # hand-crafted features
│   ├── classifier_sklearn.py  # XGBoost
│   ├── classifier_cnn.py     # 1D CNN
│   ├── classifier_ensemble.py
│   ├── pipeline.py       # end-to-end
│   ├── report.py         # JSON output
│   ├── plot.py           # visualization
│   ├── cli.py            # CLI entry
│   ├── train.py          # training scripts
│   └── evaluate.py
├── tests/                # pytest unit tests
├── scripts/              # auxiliary scripts
├── notebooks/            # report figures
├── configs/              # YAML configs
├── data/                 # raw + processed
└── models/               # trained artifacts
```

## Class labels

- `planet_candidate` — U-shaped, flat bottom, no significant secondary eclipse
- `eclipsing_binary` — V-shaped or alternating deep/shallow dips
- `grazing_transit` — long ingress, shallow flat bottom
- `instrumental_artifact` — non-periodic or single dip

## Evaluation criteria addressed

1. **Detection + classification accuracy** — XGBoost + CNN ensemble with stratified
   cross-validation on the curated dataset
2. **Parameter recovery** — trapezoid fit + MCMC uncertainties on period, depth,
   duration; benchmarked against TLS output
3. **Methods/Approach** — hybrid classical + deep (documented in the report)
4. **Visualization** — five-panel diagnostic plot per detection
