"""Training entry point for both XGBoost and CNN classifiers.

Usage:
    ps7-train --features features.csv --labels labels.csv --model-out models/xgb.joblib
    ps7-train --cnn --samples samples.npz --model-out models/cnn.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from ._logging import get_logger
from .classifier_cnn import CNNClassifier, FoldedSample
from .classifier_sklearn import XGBoostClassifier
from .features import FEATURE_COLUMNS, FeatureVector

log = get_logger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ps7-train", description="Train PS-7 classifiers")
    p.add_argument("--cnn", action="store_true", help="Train the 1D CNN instead of XGBoost")
    p.add_argument("--features", type=str, default=None, help="Path to features CSV (XGBoost)")
    p.add_argument("--labels", type=str, default=None, help="Path to labels CSV (XGBoost) — single column, header=label")
    p.add_argument("--samples", type=str, default=None, help="Path to .npz with 'flux' and 'mask' arrays (CNN)")
    p.add_argument("--cnn-labels", type=str, default=None, help="Path to .npy with CNN labels")
    p.add_argument("--model-out", type=str, required=True, help="Output model path")
    p.add_argument("--val-frac", type=float, default=0.15, help="Validation fraction")
    p.add_argument("--epochs", type=int, default=30, help="CNN training epochs")
    p.add_argument("--batch-size", type=int, default=64, help="CNN batch size")
    p.add_argument("--length", type=int, default=1024, help="CNN input length")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p


def main(argv: Optional[list] = None) -> int:
    args = _build_parser().parse_args(argv)
    np.random.seed(args.seed)
    if args.cnn:
        return _train_cnn(args)
    return _train_xgb(args)


def _train_xgb(args) -> int:
    if args.features is None or args.labels is None:
        log.error("XGBoost training requires --features and --labels")
        return 2
    log.info("Loading features from %s", args.features)
    df = pd.read_csv(args.features)
    labels = pd.read_csv(args.labels)["label"].tolist()
    if len(df) != len(labels):
        log.error("Feature/label row count mismatch: %d vs %d", len(df), len(labels))
        return 2
    # Validate column order
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        log.error("Missing feature columns: %s", missing)
        return 2
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    # Stratified split
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    val_n = int(args.val_frac * len(X))
    val_idx = idx[:val_n]
    train_idx = idx[val_n:]
    X_train, y_train = X[train_idx], [labels[i] for i in train_idx]
    X_val, y_val = X[val_idx], [labels[i] for i in val_idx]
    log.info("Training XGBoost: train=%d, val=%d", len(X_train), len(X_val))
    clf = XGBoostClassifier()
    clf.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    clf.save(args.model_out)
    log.info("Saved to %s", args.model_out)
    return 0


def _train_cnn(args) -> int:
    if args.samples is None or args.cnn_labels is None:
        log.error("CNN training requires --samples and --cnn-labels")
        return 2
    log.info("Loading CNN samples from %s", args.samples)
    blob = np.load(args.samples, allow_pickle=True)
    flux = blob["flux"]
    mask = blob["mask"]
    labels = np.load(args.cnn_labels, allow_pickle=True).tolist()
    if flux.shape[0] != len(labels):
        log.error("Sample/label count mismatch: %d vs %d", flux.shape[0], len(labels))
        return 2
    samples = [FoldedSample(flux=f, mask=m) for f, m in zip(flux, mask)]
    # Stratified split
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    val_n = int(args.val_frac * len(samples))
    val_idx = idx[:val_n]
    train_idx = idx[val_n:]
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    train_labels = [labels[i] for i in train_idx]
    val_labels = [labels[i] for i in val_idx]
    log.info("Training CNN: train=%d, val=%d, epochs=%d", len(train_samples), len(val_samples), args.epochs)
    clf = CNNClassifier(length=args.length)
    clf.fit(train_samples, train_labels, epochs=args.epochs, batch_size=args.batch_size, val_samples=val_samples, val_labels=val_labels)
    clf.save(args.model_out)
    log.info("Saved to %s", args.model_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
