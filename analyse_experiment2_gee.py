"""
analyse_experiment2_gee.py — Cluster-aware GEE analysis for Experiment 2.

Complements analyse_experiment2.py (which runs Fisher's exact tests on a
trial-level contingency table, ignoring within-participant correlation) by
fitting a generalised estimating equations (GEE) logistic regression with
session_id as the clustering variable.

Model
-----
    agrees_with_lr ~ condition
    family   = Binomial (logit link)
    cluster  = session_id
    cov      = exchangeable working correlation, cluster-robust SEs

Reproduces the contrasts reported in Section 5.3.3 of the dissertation:
    B vs A:  log-odds = -0.30, SE = 0.36, z = -0.82, p = 0.413
    C vs A:  log-odds = -0.34, SE = 0.71, z = -0.48, p = 0.631

Usage
-----
    python analyse_experiment2_gee.py

Outputs
-------
    reports/experiment2_gee.json   - GEE coefficient table and contrasts

Requirements
------------
    statsmodels (add to environment.yml: `statsmodels=0.14.*`)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial

# Paths and exclusion constants reused from analyse_experiment2.py
RESULTS_PATH      = Path("reports/experiment2_results.csv")
MANIP_PATH        = Path("reports/experiment2_manipulation.csv")
OUT_PATH          = Path("reports/experiment2_gee.json")
PRE_FIX_C_SESSION = "[session-id]"
ZERO_DIFF_CASES   = {"C11", "C33", "C34", "C53", "C54"}


def load_clean(results_path: Path, manip_path: Path) -> pd.DataFrame:
    """
    Apply the same four exclusions documented in analyse_experiment2.py:
    deduplicate, drop pre-fix C session, drop zero-diff cases, apply
    manipulation check filter.
    """
    raw = pd.read_csv(results_path)
    df  = raw.drop_duplicates(subset=["session_id", "dilemma_number"], keep="first")
    df  = df[df["session_id"] != PRE_FIX_C_SESSION]
    df  = df[~df["case_id"].isin(ZERO_DIFF_CASES)].copy()
    df["agrees_with_lr"] = pd.to_numeric(df["agrees_with_lr"], errors="coerce")

    # Manipulation check filter (matches analyse_experiment2.py logic)
    if manip_path.exists():
        mc = pd.read_csv(manip_path).drop_duplicates("session_id")
        mc_pass = set(
            mc[
                (mc["condition"] == "A")
                | ((mc["condition"].isin(["B", "C"])) & (mc["mc_answer"] == "Yes"))
            ]["session_id"]
        )
        all_ids   = set(df["session_id"].unique())
        recorded  = set(mc["session_id"].unique())
        no_record = all_ids - recorded
        no_record_a = set(
            df[(df["session_id"].isin(no_record)) & (df["condition"] == "A")]
            ["session_id"].unique()
        )
        keep = mc_pass | no_record_a
        df = df[df["session_id"].isin(keep)].copy()

    return df.dropna(subset=["agrees_with_lr"])


def fit_gee(df: pd.DataFrame) -> dict:
    """
    Fit a GEE logistic model with session_id clustering and exchangeable
    working correlation.  Returns a JSON-serialisable summary of the
    fixed-effect coefficients.
    """
    # Dummy-code condition with A as the reference level
    d = pd.get_dummies(df["condition"], prefix="cond", drop_first=False)
    if "cond_A" in d.columns:
        d = d.drop(columns=["cond_A"])  # A is the baseline

    X = sm.add_constant(d.astype(float))
    y = df["agrees_with_lr"].astype(int).to_numpy()
    groups = df["session_id"].to_numpy()

    model = GEE(y, X, groups=groups, family=Binomial(), cov_struct=Exchangeable())
    fit = model.fit()

    # Build a summary table that matches the report's framing
    contrasts = {}
    for name in fit.params.index:
        contrasts[name] = {
            "coef":  float(fit.params[name]),
            "se":    float(fit.bse[name]),
            "z":     float(fit.tvalues[name]),
            "p":     float(fit.pvalues[name]),
        }

    return {
        "n_observations":  int(len(y)),
        "n_clusters":      int(pd.Series(groups).nunique()),
        "family":          "Binomial(logit)",
        "cov_struct":      "Exchangeable",
        "coefficients":    contrasts,
        "report_text":     (
            "Section 5.3.3: log-odds contrasts are reported relative to "
            "Condition A (control). Negative values indicate lower agreement "
            "with the LR prediction than control."
        ),
    }


def main() -> None:
    print("Loading and cleaning Experiment 2 data...")
    df = load_clean(RESULTS_PATH, MANIP_PATH)
    print(f"  {len(df)} responses across {df['session_id'].nunique()} sessions")
    print(f"  By condition: {df.groupby('condition')['session_id'].nunique().to_dict()}")

    print("\nFitting GEE logistic regression (cluster=session_id, exchangeable)...")
    result = fit_gee(df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved {OUT_PATH}")
    print("\nFixed-effect coefficients:")
    print(f"  {'term':<12} {'coef':>8} {'se':>8} {'z':>8} {'p':>8}")
    for name, row in result["coefficients"].items():
        print(f"  {name:<12} "
              f"{row['coef']:>8.3f} {row['se']:>8.3f} "
              f"{row['z']:>8.3f} {row['p']:>8.3f}")


if __name__ == "__main__":
    main()