"""
ablation_study.py — Retrain LR without occupation features and compare metrics.

Removes the three occupation features (diff_doctor, diff_executive,
diff_homeless) and compares accuracy, log-loss, Brier, and ECE against the
full model on the held-out test split.

Motivation
----------
The occupation features encode social-status preferences that no ethical
framework would endorse as autonomous vehicle design principles. If removing
them produces negligible accuracy loss, this provides empirical grounds for
a fairer model variant that does not penalise individuals by occupation.

Usage
-----
    python ablation_study.py

Outputs
-------
    reports/ablation_results.csv   - metrics table (full vs ablated)
    reports/ablation_coefs.png     - side-by-side coefficient bar charts
    reports/ablation_calibration.png - calibration curves overlaid

Requirements
------------
    pyarrow, scikit-learn, joblib, matplotlib, numpy, pandas
    Data at: data/processed/train_small.parquet, test_small.parquet
    Existing model at: models/logit.joblib, models/feature_names.npy
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import GridSearchCV

# ---------------------------------------------------------------------------
# Paths — adjust if your layout differs
# ---------------------------------------------------------------------------
TRAIN_PATH = Path("data/processed/train_small.parquet")
TEST_PATH  = Path("data/processed/test_small.parquet")
MODEL_PATH = Path("models/logit.joblib")
FEATS_PATH = Path("models/feature_names.npy")
OUT_DIR    = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Occupation features to remove in the ablated model
OCCUPATION_FEATURES = {"diff_doctor", "diff_executive", "diff_homeless"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_cv_coefs(cal_model: CalibratedClassifierCV,
                     feature_names: list[str]) -> np.ndarray:
    """
    Safely extract and average logistic regression coefficients across
    calibration CV folds.  Required because CalibratedClassifierCV wraps
    the base estimator, so coefficients are stored per-fold.
    """
    coef_list = []
    for calibrated in cal_model.calibrated_classifiers_:
        est = calibrated.estimator
        if hasattr(est, "best_estimator_"):
            est = est.best_estimator_
        if hasattr(est, "coef_"):
            coef_list.append(est.coef_[0])
    if not coef_list:
        raise RuntimeError("Could not extract coefficients from calibrated model.")
    return np.mean(coef_list, axis=0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray,
                n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE): probability-weighted mean absolute
    difference between predicted confidence and observed frequency.
    Lower is better; 0.0 is perfect calibration.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        bin_conf = y_prob[mask].mean()
        bin_acc  = y_true[mask].mean()
        ece += mask.sum() / len(y_true) * abs(bin_conf - bin_acc)
    return float(ece)


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray,
                 metric_fn, n_bootstrap: int = 2000,
                 ci: float = 0.95, seed: int = 42) -> tuple[float, float]:
    """
    Non-parametric bootstrap confidence interval for a scalar metric.

    Parameters
    ----------
    y_true      : ground-truth labels
    y_prob      : predicted probabilities (class 1)
    metric_fn   : callable(y_true, y_prob) -> float
    n_bootstrap : number of bootstrap resamples
    ci          : confidence level (default 95%)
    seed        : random seed for reproducibility

    Returns
    -------
    (lower, upper) bounds of the CI
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_scores = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_scores[i] = metric_fn(y_true[idx], y_prob[idx])
    alpha = (1 - ci) / 2
    return (float(np.quantile(boot_scores, alpha)),
            float(np.quantile(boot_scores, 1 - alpha)))


def train_model(X_train: pd.DataFrame,
                y_train: pd.Series) -> CalibratedClassifierCV:
    """
    Train logistic regression with grid search over C, wrapped in
    isotonic-regression calibration (5-fold CV). Mirrors train_logit.py
    exactly so results are comparable.
    """
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, solver="lbfgs"),
        {"C": [0.1, 1, 10]},
        cv=5, scoring="neg_log_loss", n_jobs=1, refit=True,
    )
    grid.fit(X_train, y_train)

    cal = CalibratedClassifierCV(
        grid.best_estimator_, method="isotonic", cv=5
    )
    cal.fit(X_train, y_train)
    return cal


def evaluate(model: CalibratedClassifierCV,
             X_test: pd.DataFrame,
             y_test: np.ndarray,
             label: str) -> dict:
    """
    Compute accuracy, log-loss, Brier score, ECE, and 95% bootstrap CIs
    for accuracy and ECE.
    """
    p    = model.predict_proba(X_test)[:, 1]
    yhat = (p >= 0.5).astype(int)

    acc   = accuracy_score(y_test, yhat)
    ll    = log_loss(y_test, p)
    brier = brier_score_loss(y_test, p)
    ece   = compute_ece(y_test, p)

    # Metric functions for bootstrap
    def acc_fn(yt, yp): return accuracy_score(yt, (yp >= 0.5).astype(int))
    def ece_fn(yt, yp): return compute_ece(yt, yp)

    acc_lo, acc_hi = bootstrap_ci(y_test, p, acc_fn)
    ece_lo, ece_hi = bootstrap_ci(y_test, p, ece_fn)

    return {
        "model":       label,
        "accuracy":    round(acc,   4),
        "acc_ci_lo":   round(acc_lo, 4),
        "acc_ci_hi":   round(acc_hi, 4),
        "log_loss":    round(ll,    4),
        "brier":       round(brier, 4),
        "ece":         round(ece,   5),
        "ece_ci_lo":   round(ece_lo, 5),
        "ece_ci_hi":   round(ece_hi, 5),
        "_probs":      p,   # internal, removed before saving CSV
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading data...")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df  = pd.read_parquet(TEST_PATH)

    all_features = [c for c in train_df.columns if c.startswith("diff_")]
    abl_features = [f for f in all_features if f not in OCCUPATION_FEATURES]

    y_train = train_df["y"].astype(int).to_numpy()
    y_test  = test_df["y"].astype(int).to_numpy()

    # ------------------------------------------------------------------
    # Full model: load existing (no retraining needed)
    # ------------------------------------------------------------------
    print("Loading existing full model...")
    full_model  = joblib.load(MODEL_PATH)
    full_feats  = list(np.load(FEATS_PATH, allow_pickle=True))
    X_test_full = test_df[full_feats]
    full_result = evaluate(full_model, X_test_full, y_test,
                           label="Full model (12 features)")

    # ------------------------------------------------------------------
    # Ablated model: retrain without occupation features
    # ------------------------------------------------------------------
    print(f"Retraining ablated model ({len(abl_features)} features)...")
    X_train_abl = train_df[abl_features]
    X_test_abl  = test_df[abl_features]
    abl_model   = train_model(X_train_abl, y_train)
    abl_result  = evaluate(abl_model, X_test_abl, y_test,
                           label=f"Ablated model ({len(abl_features)} features, "
                                 f"no occupation)")

    # ------------------------------------------------------------------
    # Majority-class baseline
    # ------------------------------------------------------------------
    majority    = int(pd.Series(y_train).mode()[0])
    base_p      = np.full(len(y_test), float(majority))
    base_acc    = accuracy_score(y_test, np.full(len(y_test), majority))
    base_result = {
        "model":     "Majority-class baseline",
        "accuracy":  round(base_acc, 4),
        "acc_ci_lo": "—", "acc_ci_hi": "—",
        "log_loss":  round(log_loss(y_test, np.clip(base_p, 1e-7, 1-1e-7)), 4),
        "brier":     round(brier_score_loss(y_test, base_p), 4),
        "ece":       "—", "ece_ci_lo": "—", "ece_ci_hi": "—",
        "_probs":    None,
    }

    # ------------------------------------------------------------------
    # Save metrics CSV
    # ------------------------------------------------------------------
    results = [base_result, full_result, abl_result]
    save_cols = [k for k in results[0] if not k.startswith("_")]
    pd.DataFrame(results)[save_cols].to_csv(
        OUT_DIR / "ablation_results.csv", index=False
    )
    print("\n=== Ablation Results ===")
    for r in results:
        print(f"\n{r['model']}")
        print(f"  Accuracy : {r['accuracy']}"
              + (f"  (95% CI: {r['acc_ci_lo']}-{r['acc_ci_hi']})"
                 if r['acc_ci_lo'] != "—" else ""))
        print(f"  Log-loss : {r['log_loss']}")
        print(f"  Brier    : {r['brier']}")
        print(f"  ECE      : {r['ece']}"
              + (f"  (95% CI: {r['ece_ci_lo']}-{r['ece_ci_hi']})"
                 if r.get('ece_ci_lo') not in ("—", None) else ""))

    # ------------------------------------------------------------------
    # Figure 1: side-by-side coefficient bar charts
    # ------------------------------------------------------------------
    print("\nGenerating coefficient comparison plot...")
    full_coefs = extract_cv_coefs(full_model, full_feats)
    abl_coefs  = extract_cv_coefs(abl_model, abl_features)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

    def _coef_plot(ax, coefs, features, title):
        order = np.argsort(coefs)
        ax.barh(np.array(features)[order], coefs[order], color="#1f77b4")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Coefficient (log-odds)")
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=8)

    _coef_plot(axes[0], full_coefs, full_feats,
               f"Full model ({len(full_feats)} features)")
    _coef_plot(axes[1], abl_coefs, abl_features,
               f"Ablated model ({len(abl_features)} features)")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_coefs.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / 'ablation_coefs.png'}")

    # ------------------------------------------------------------------
    # Figure 2: overlaid calibration curves
    # ------------------------------------------------------------------
    print("Generating calibration comparison plot...")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for result, colour, ls in [
        (full_result, "#1f77b4", "-"),
        (abl_result,  "#ff7f0e", "--"),
    ]:
        fop, mpv = calibration_curve(y_test, result["_probs"],
                                     n_bins=10, strategy="uniform")
        ax.plot(mpv, fop, marker="o", color=colour, linestyle=ls,
                label=f"{result['model']} (ECE={result['ece']:.4f})")

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration curves: full vs ablated model")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_calibration.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / 'ablation_calibration.png'}")

    print(f"\nResults saved to {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()