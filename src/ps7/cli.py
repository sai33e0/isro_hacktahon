"""Command-line interface for the PS-7 pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from ._logging import get_logger
from .pipeline import run_pipeline
from .report import write_json

log = get_logger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ps7-pipeline",
        description="AI-driven exoplanet transit detection (ISRO PS-7)",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tic", type=int, help="TIC ID to download from MAST")
    src.add_argument("--fits", type=str, help="Path to a TESS FITS light curve file")
    p.add_argument("--sector", type=int, default=None, help="TESS sector (for --tic)")
    p.add_argument("--xgb-model", type=str, default=None, help="Path to a trained XGBoost joblib")
    p.add_argument("--cnn-model", type=str, default=None, help="Path to a trained CNN .pt")
    p.add_argument("--out", type=str, default="result.json", help="Output JSON path")
    p.add_argument("--plot-dir", type=str, default="plots", help="Directory for diagnostic plots")
    p.add_argument("--quiet", action="store_true", help="Reduce log verbosity")
    return p


def main(argv: Optional[list] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.quiet:
        log.setLevel("WARNING")
    try:
        result = run_pipeline(
            tic_id=args.tic,
            fits_path=args.fits,
            sector=args.sector,
            xgb_model=args.xgb_model,
            cnn_model=args.cnn_model,
            plot_dir=args.plot_dir,
        )
    except Exception as exc:  # noqa: BLE001
        log.error("Pipeline failed: %s", exc)
        return 1

    write_json(result, args.out)
    print(json.dumps(result.to_json_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
