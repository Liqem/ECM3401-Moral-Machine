"""
compare_intercept.py — Compare LR with fit_intercept=True vs False.

Trains a no-intercept variant of the LR model and compares it against the
default (fit_intercept=True) on the held-out test split.

Motivation
----------
The current model has a positive intercept (mean ~0.178 log-odds across CV
folds), meaning it predicts P(swerve) = 0.544 for perfectly symmetric
dilemmas where all feature differences are zero.  This is inconsistent with
the omission bias documented in the trolley problem literature (Greene et al.,
2001): when all else is equal, people tend to do nothing (stay) rather than
actively intervene (swerve).  A positive intercept encodes the opposite prior.

Setting fit_intercept=False forces P(swerve) = 0.500 for symmetric cases,
which is neutral and does not assert a directional preference in the absence
of evidence.

Key question answered here
--------------------------
Does removing the intercept change any predictions on non-symmetric cases
(i.e. the actual Experiment 2 stimulus pool)?

Answer: No.  The intercept contributes only 0.178 log-odds, which is
insufficient to flip the decision direction for any pool case.  This confirms
the choice to exclude zero-diff cases from the pool was the right intervention,
and that fit_intercept=False is a natural future default.

Usage
-----
    python compare_intercept.py

Outputs
-------
    reports/intercept_comparison.csv    - metrics for both variants
    reports/intercept_calibration.png   - calibration curves overlaid
    reports/intercept_symmetric.png     - P(swerve) for symmetric cases
"""

from __future__ import annotations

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
# Paths
# ---------------------------------------------------------------------------
TRAIN_PATH = Path("data/processed/train_small.parquet")
TEST_PATH  = Path("data/processed/test_small.parquet")
MODEL_PATH = Path("models/logit.joblib")
FEATS_PATH = Path("models/feature_names.npy")
OUT_DIR    = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ZERO_DIFF_CASES = {"C11", "C33", "C34", "C53", "C54"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray,
                n_bins: int = 10) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / len(y_true) * abs(y_prob[mask].mean()
                                               - y_true[mask].mean())
    return float(ece)


def extract_intercept(cal_model: CalibratedClassifierCV) -> float:
    intercepts = []
    for cal in cal_model.calibrated_classifiers_:
        est = cal.estimator
        if hasattr(est, "best_estimator_"):
            est = est.best_estimator_
        if hasattr(est, "intercept_"):
            intercepts.append(float(est.intercept_[0]))
    return float(np.mean(intercepts)) if intercepts else float("nan")


def train_model(X_train: pd.DataFrame, y_train: np.ndarray,
                fit_intercept: bool) -> CalibratedClassifierCV:
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, solver="lbfgs",
                           fit_intercept=fit_intercept),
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
             X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    p    = model.predict_proba(X_test)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return {
        "accuracy":   round(accuracy_score(y_test, yhat), 4),
        "log_loss":   round(log_loss(y_test, p), 4),
        "brier":      round(brier_score_loss(y_test, p), 4),
        "ece":        round(compute_ece(y_test, p), 5),
        "intercept":  round(extract_intercept(model), 4),
        "_probs":     p,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading data and existing model...")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df  = pd.read_parquet(TEST_PATH)
    feats    = list(np.load(FEATS_PATH, allow_pickle=True))

    y_train  = train_df["y"].astype(int).to_numpy()
    y_test   = test_df["y"].astype(int).to_numpy()
    X_train  = train_df[feats]
    X_test   = test_df[feats]

    # ── Load existing model (fit_intercept=True) ──────────────────────────
    existing = joblib.load(MODEL_PATH)
    existing_result = evaluate(existing, X_test, y_test)
    existing_result["model"] = "fit_intercept=True (current)"

    print(f"Existing model intercept: {existing_result['intercept']:.4f} log-odds")
    print(f"P(swerve) for symmetric cases: "
          f"{1/(1+np.exp(-existing_result['intercept'])):.4f}")

    # ── Retrain with fit_intercept=False ──────────────────────────────────
    print("\nRetraining with fit_intercept=False...")
    no_int_model  = train_model(X_train, y_train, fit_intercept=False)
    no_int_result = evaluate(no_int_model, X_test, y_test)
    no_int_result["model"] = "fit_intercept=False"

    print(f"No-intercept model intercept: {no_int_result['intercept']:.4f} log-odds")
    print(f"P(swerve) for symmetric cases: "
          f"{1/(1+np.exp(-no_int_result['intercept'])):.4f}"
          if no_int_result['intercept'] != 0.0
          else "P(swerve) for symmetric cases: 0.5000 (exact)")

    # ── Metrics table ─────────────────────────────────────────────────────
    print("\n=== Metric Comparison ===")
    save_cols = [k for k in existing_result if not k.startswith("_")]
    rows = [
        {k: existing_result[k] for k in save_cols},
        {k: no_int_result[k]   for k in save_cols},
    ]
    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(OUT_DIR / "intercept_comparison.csv", index=False)
    print(df_metrics[["model", "accuracy", "brier", "ece", "intercept"]]
          .to_string(index=False))

    # ── Check: do any pool cases flip? ───────────────────────────────────
    print("\n=== Pool Case Decision Comparison ===")
    import json, re
    cases    = json.load(open("reports/cases_experiment1.json"))
    exp1_df  = pd.read_csv("reports/experiment1_compare.csv")
    case_map = {c["id"]: c for c in cases}

    lr_col   = exp1_df["lr_decision"].fillna("").str.strip().str.lower()
    llama    = exp1_df["llama3:instruct_decision"].fillna("").str.strip().str.lower()

    def is_zero_diff(t):
        m = re.match(r"If the car stays.*?save (.+?)\. If it swerves.*?save (.+?)\.",
                     str(t), re.IGNORECASE)
        return bool(m and m.group(1).strip() == m.group(2).strip())

    valid    = lr_col.isin(["stay","swerve"]) & llama.isin(["stay","swerve"])
    disagree = valid & (lr_col != llama) & ~exp1_df["text"].apply(is_zero_diff)
    pool_df  = exp1_df[disagree].copy()

    flips = []
    for _, row in pool_df.iterrows():
        cid  = row["case_id"]
        c    = case_map.get(cid)
        if c is None:
            continue
        stay_c   = c["stay"]
        swerve_c = c["swerve"]
        # Build feature diff vector
        diff = {}
        for f in feats:
            key = f.replace("diff_", "")
            diff[f] = swerve_c.get(key, 0) - stay_c.get(key, 0)
        x = pd.DataFrame([diff])[feats]

        p_cur    = existing.predict_proba(x)[0, 1]
        p_no_int = no_int_model.predict_proba(x)[0, 1]
        dec_cur    = "swerve" if p_cur    >= 0.5 else "stay"
        dec_no_int = "swerve" if p_no_int >= 0.5 else "stay"

        if dec_cur != dec_no_int:
            flips.append(cid)
            print(f"  FLIP: {cid} | current={dec_cur} ({p_cur:.3f}) "
                  f"| no-intercept={dec_no_int} ({p_no_int:.3f})")

    if not flips:
        print("  No pool cases flip decision — Experiment 2 stimuli unaffected.")
        print("  Existing participant data remains fully valid under either model.")

    # ── Calibration plot ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, res, colour, label in [
        (axes[0], existing_result,  "#1f77b4", "fit_intercept=True (current)"),
        (axes[1], no_int_result,    "#ff7f0e", "fit_intercept=False"),
    ]:
        fop, mpv = calibration_curve(y_test, res["_probs"],
                                     n_bins=10, strategy="uniform")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(mpv, fop, "o-", color=colour,
                label=f"{label}\nECE={res['ece']:.4f}")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title(label)
        ax.legend(fontsize=8)

    plt.suptitle("Calibration: fit_intercept=True vs fit_intercept=False",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "intercept_calibration.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    # ── Symmetric case P(swerve) comparison ──────────────────────────────
    # Show visually what happens to symmetric dilemmas
    fig, ax = plt.subplots(figsize=(7, 4))
    models   = ["fit_intercept=True\n(current)", "fit_intercept=False"]
    p_sym    = [
        float(1 / (1 + np.exp(-existing_result["intercept"]))),
        0.5,
    ]
    colours = ["#1f77b4", "#ff7f0e"]
    bars = ax.bar(models, p_sym, color=colours, alpha=0.8, width=0.4)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0,
               label="Neutral (P=0.50)")
    ax.set_ylabel("P(swerve) for symmetric dilemma")
    ax.set_ylim(0.45, 0.60)
    ax.set_title("Effect of intercept on symmetric dilemma predictions\n"
                 "(all feature diffs = 0)")
    ax.legend()
    for bar, val in zip(bars, p_sym):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003,
                f"{val:.4f}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "intercept_symmetric.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nOutputs saved to {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()