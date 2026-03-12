"""
score_parquet.py — Evaluate the trained model on a Parquet split.

Prints accuracy, log-loss, and Brier score.  Run on the test split to
produce the headline metrics reported in the dissertation; run on the
validation split during model selection.

Usage:
    python -m src.eval.score_parquet
    python -m src.eval.score_parquet data/processed/val_small.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss


def score(path: str = "data/processed/test_small.parquet") -> None:
    """Load *path*, score the trained model, and print results."""
    feats = np.load("models/feature_names.npy", allow_pickle=True)
    model = joblib.load("models/logit.joblib")

    df   = pd.read_parquet(path)
    X    = df[list(feats)]
    y    = df["y"].astype(int).to_numpy()
    p    = model.predict_proba(X)[:, 1]
    yhat = (p >= 0.5).astype(int)

    majority_baseline = max(y.mean(), 1 - y.mean())

    print(f"Split      : {path}")
    print(f"N          : {len(y)}")
    print(f"Baseline   : {majority_baseline:.3f}  (majority class)")
    print(f"Accuracy   : {accuracy_score(y, yhat):.3f}")
    print(f"Log-loss   : {log_loss(y, p):.4f}")
    print(f"Brier      : {brier_score_loss(y, p):.4f}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/test_small.parquet"
    score(path)
