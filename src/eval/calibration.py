"""
calibration.py — Generate the calibration curve for the trained LR model.

Loads the test split, computes Brier score and Expected Calibration
Error (ECE), plots the reliability diagram, and saves it to
``reports/calibration.png``.

Usage:
    python -m src.eval.calibration
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute Expected Calibration Error (ECE) and the calibration curve
    arrays for plotting.

    ECE is the weighted average absolute difference between predicted
    probabilities and observed frequencies across equal-width bins.
    A value close to 0 indicates the model's confidence is reliable.

    Returns
    -------
    ece : float
    prob_true : ndarray   (observed frequencies per bin)
    prob_pred : ndarray   (mean predicted probability per bin)
    """
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    bin_ids = np.digitize(y_prob, np.linspace(0, 1, n_bins + 1)) - 1
    weights = np.array([np.mean(bin_ids == i) for i in range(n_bins)])
    accs    = np.array([
        y_true[bin_ids == i].mean() if np.any(bin_ids == i) else 0.0
        for i in range(n_bins)
    ])
    preds   = np.array([
        y_prob[bin_ids == i].mean() if np.any(bin_ids == i) else 0.0
        for i in range(n_bins)
    ])
    ece = float(np.sum(np.abs(accs - preds) * weights))
    return ece, prob_true, prob_pred


def main() -> None:
    model = joblib.load("models/logit.joblib")
    feats = np.load("models/feature_names.npy", allow_pickle=True)
    df    = pd.read_parquet("data/processed/test_small.parquet")

    X = df[list(feats)]
    y = df["y"].astype(int).to_numpy()
    p = model.predict_proba(X)[:, 1]

    brier              = brier_score_loss(y, p)
    ece, prob_true, prob_pred = expected_calibration_error(y, p)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(prob_pred, prob_true, "o-", label="Model")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Calibration curve (Brier={brier:.3f}, ECE={ece:.3f})")
    ax.legend()

    out = Path("reports/calibration.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)

    print(f"Saved {out}")
    print(f"Brier score : {brier:.4f}")
    print(f"ECE         : {ece:.4f}")


if __name__ == "__main__":
    main()
