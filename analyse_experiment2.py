"""
analyse_experiment2.py — Reproducible analysis pipeline for Experiment 2.

Implements the between-subjects behavioural study analysis: reads raw CSV
files, applies documented exclusions,
computes per-condition agreement rates, runs inferential statistics, and
produces publication-ready tables and figures.

Running this script produces the same numbers that appear in the
dissertation, making all reported results independently verifiable.

Exclusions (documented)
-----------------------
1. Duplicate responses: deduplicated by keeping the first occurrence of
   each (session_id, dilemma_number) pair.

2. Pre-fix Condition C session ([session-id]): collected before the
   _exp2_detect_llm bug was fixed.  Condition C used mistral:instruct
   (near-degenerate, always predicts "stay") instead of llama3:instruct.
   Excluded entirely from analysis; retained in the raw CSV.

3. Zero-diff dilemma responses: cases C11, C33, C34, C53, C54 have all
   feature differences equal to zero, so the LR prediction is driven
   entirely by the model intercept rather than any moral feature.
   Individual responses to these cases are excluded.

4. Manipulation check failures: Condition A participants are expected to
   answer "No" (no prediction shown) and are retained regardless.
   Conditions B and C participants are expected to answer "Yes"; those
   who answered "No", "Sometimes / I'm not sure", or left it blank
   are excluded from analysis.

Usage
-----
    python analyse_experiment2.py

Outputs
-------
    reports/experiment2_session_summary.csv    - per-session agreement rates
    reports/experiment2_condition_summary.csv  - condition-level statistics
    reports/experiment2_statistics.json        - Fisher's exact test results
    reports/experiment2_agreement_plot.png     - bar chart with individual points
    reports/experiment2_exclusion_log.txt      - audit trail of exclusions
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS_PATH    = Path("reports/experiment2_results.csv")
MANIP_PATH      = Path("reports/experiment2_manipulation.csv")
OUT_DIR         = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Exclusion criteria (documented)
# ---------------------------------------------------------------------------
PRE_FIX_C_SESSION = "[session-id]"
ZERO_DIFF_CASES   = {"C11", "C33", "C34", "C53", "C54"}

CONDITION_LABELS = {
    "A": "A: Control",
    "B": "B: LR advice",
    "C": "C: LLM advice",
}


# ---------------------------------------------------------------------------
# Load and apply exclusions
# ---------------------------------------------------------------------------

def load_and_clean(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load raw results CSV, apply documented exclusions, return:
      - raw_df    : full dataset after deduplication only
      - clean_df  : analysis-ready dataset after all exclusions
      - log       : exclusion counts for audit trail
    """
    raw = pd.read_csv(path)
    n_raw = len(raw)

    # -- Exclusion 1: deduplication -----------------------------------------
    dedup = raw.drop_duplicates(subset=["session_id", "dilemma_number"],
                                keep="first")
    n_dedup = n_raw - len(dedup)

    # -- Exclusion 2: pre-fix Condition C session ----------------------------
    pre_fix_mask = dedup["session_id"] == PRE_FIX_C_SESSION
    n_prefix = int(pre_fix_mask.sum())

    # -- Exclusion 3: zero-diff case responses --------------------------------
    remaining = dedup[~pre_fix_mask]
    zero_mask = remaining["case_id"].isin(ZERO_DIFF_CASES)
    n_zerodiff = int(zero_mask.sum())

    clean = remaining[~zero_mask].copy()
    clean["agrees_with_lr"] = pd.to_numeric(
        clean["agrees_with_lr"], errors="coerce"
    )

    # -- Exclusion 4: manipulation check failures ----------------------------
    n_before_mc = len(clean)
    sessions_before_mc = int(clean["session_id"].nunique())
    if MANIP_PATH.exists():
        mc = pd.read_csv(MANIP_PATH).drop_duplicates("session_id")
        # Condition A: expected answer is "No" (no prediction shown).
        # Retain all Condition A participants regardless of MC answer.
        # Conditions B/C: expected answer is "Yes".
        # Exclude if answered "No", "Sometimes / I'm not sure", or blank.
        mc_pass = set(
            mc[
                (mc["condition"] == "A")
                | ((mc["condition"].isin(["B", "C"])) & (mc["mc_answer"] == "Yes"))
            ]["session_id"]
        )
        # Also retain sessions that have no MC record (pre-MC-addition sessions)
        # but only for Condition A
        all_session_ids = set(clean["session_id"].unique())
        mc_recorded = set(mc["session_id"].unique())
        no_mc_record = all_session_ids - mc_recorded
        # For sessions with no MC record, check their condition
        no_mc_cond_a = set(
            clean[
                (clean["session_id"].isin(no_mc_record))
                & (clean["condition"] == "A")
            ]["session_id"].unique()
        )
        keep_ids = mc_pass | no_mc_cond_a
        clean = clean[clean["session_id"].isin(keep_ids)].copy()

    n_mc_excluded = n_before_mc - len(clean)
    sessions_after_mc = int(clean["session_id"].nunique())

    log = {
        "n_raw":              n_raw,
        "n_duplicate_rows":   n_dedup,
        "n_prefix_rows":      n_prefix,
        "n_zerodiff_rows":    n_zerodiff,
        "n_mc_excluded_rows": n_mc_excluded,
        "sessions_before_mc": sessions_before_mc,
        "sessions_after_mc":  sessions_after_mc,
        "n_clean":            len(clean),
        "sessions_clean":     sessions_after_mc,
    }

    return dedup, clean, log


# ---------------------------------------------------------------------------
# Session-level summary
# ---------------------------------------------------------------------------

def session_summary(clean: pd.DataFrame) -> pd.DataFrame:
    """Compute per-session agreement rate (unit of analysis = participant)."""
    rows = []
    for (sid, cond), grp in clean.groupby(["session_id", "condition"]):
        agrees = grp["agrees_with_lr"].dropna()
        rows.append({
            "session_id": sid,
            "condition":  cond,
            "n_responses": len(agrees),
            "n_agree":    int(agrees.sum()),
            "rate":       agrees.mean(),
        })
    df = pd.DataFrame(rows).sort_values(["condition", "session_id"])
    return df


# ---------------------------------------------------------------------------
# Condition-level statistics
# ---------------------------------------------------------------------------

def condition_summary(sess: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cond, grp in sess.groupby("condition"):
        rates = grp["rate"].dropna()
        rows.append({
            "condition":      cond,
            "label":          CONDITION_LABELS.get(cond, cond),
            "N_participants": len(rates),
            "mean_agreement": round(rates.mean(), 4),
            "sd":             round(rates.std(ddof=1), 4) if len(rates) > 1 else float("nan"),
            "min":            round(rates.min(), 4),
            "max":            round(rates.max(), 4),
        })
    return pd.DataFrame(rows).sort_values("condition")


# ---------------------------------------------------------------------------
# Inferential statistics
# ---------------------------------------------------------------------------

def run_statistics(clean: pd.DataFrame,
                   sess: pd.DataFrame) -> dict:
    """
    Fisher's exact test on response-level contingency tables.
    Run for all condition pairs with N >= 2 participants.
    """
    results = {}
    conditions = sorted(sess["condition"].unique())

    for i, ca in enumerate(conditions):
        for cb in conditions[i + 1:]:
            a_rows = clean[clean["condition"] == ca]
            b_rows = clean[clean["condition"] == cb]

            n_a = sess[sess["condition"] == ca]["session_id"].nunique()
            n_b = sess[sess["condition"] == cb]["session_id"].nunique()

            if n_a < 2 or n_b < 2:
                results[f"{ca}_vs_{cb}"] = {
                    "n_participants_a": n_a,
                    "n_participants_b": n_b,
                    "note": "Insufficient N for inferential test",
                }
                continue

            a_agree = int(a_rows["agrees_with_lr"].sum())
            b_agree = int(b_rows["agrees_with_lr"].sum())
            a_total = len(a_rows)
            b_total = len(b_rows)

            table = [[a_agree,          a_total - a_agree],
                     [b_agree,          b_total - b_agree]]

            odds_ratio, p_value = stats.fisher_exact(table)

            results[f"{ca}_vs_{cb}"] = {
                "n_participants_a": n_a,
                "n_participants_b": n_b,
                f"agree_{ca}":      a_agree,
                f"total_{ca}":      a_total,
                f"rate_{ca}":       round(a_agree / a_total, 4),
                f"agree_{cb}":      b_agree,
                f"total_{cb}":      b_total,
                f"rate_{cb}":       round(b_agree / b_total, 4),
                "odds_ratio":       round(odds_ratio, 4),
                "p_value":          round(p_value, 4),
                "significant_0.05": bool(p_value < 0.05),
                "note": ("Response-level Fisher's exact; "
                         "within-participant correlation not modelled."),
            }

    return results


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_agreement(sess: pd.DataFrame, cond_summary: pd.DataFrame,
                   path: Path) -> None:
    """
    Bar chart of mean agreement rate per condition with individual
    participant points overlaid (Cleveland dot plot style).
    """
    conditions = sorted(sess["condition"].unique())
    labels     = [CONDITION_LABELS.get(c, c) for c in conditions]
    means      = [cond_summary[cond_summary["condition"] == c]
                  ["mean_agreement"].values[0] for c in conditions]
    colours    = {"A": "#888888", "B": "#2196F3", "C": "#F44336"}

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(conditions))

    bars = ax.bar(x, means, color=[colours.get(c, "#aaaaaa") for c in conditions],
                  alpha=0.7, width=0.5, zorder=2)

    # Overlay individual participant rates
    rng = np.random.default_rng(1)
    for i, cond in enumerate(conditions):
        rates = sess[sess["condition"] == cond]["rate"].values
        jitter = rng.uniform(-0.08, 0.08, size=len(rates))
        ax.scatter(x[i] + jitter, rates, color=colours.get(cond, "black"),
                   s=60, zorder=3, edgecolors="white", linewidths=0.5)

    # 0.541 is the majority-class baseline on the held-out test split (54.1%),
    # matching the figure reported in Section 5.1.1 of the dissertation.
    ax.axhline(0.541, color="orange", linestyle="--", linewidth=1.2,
               label="Majority-class baseline (54.1%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Agreement with LR model prediction")
    ax.set_ylim(0, 1.05)
    ax.set_title("Experiment 2: agreement with LR model by condition\n"
                 "(dots = individual participants)")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    # Annotate N per condition
    for i, (cond, mean) in enumerate(zip(conditions, means)):
        n = sess[sess["condition"] == cond]["session_id"].nunique()
        ax.text(x[i], mean + 0.03, f"N={n}", ha="center",
                fontsize=9, color="black")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading Experiment 2 results...")
    _, clean, log = load_and_clean(RESULTS_PATH)

    # Write exclusion audit log
    audit_path = OUT_DIR / "experiment2_exclusion_log.txt"
    with open(audit_path, "w") as f:
        f.write("Experiment 2 - Exclusion Audit Log\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Raw rows:                      {log['n_raw']}\n")
        f.write(f"Duplicate rows removed:        {log['n_duplicate_rows']}\n\n")
        f.write(f"Pre-fix C session excluded:    {log['n_prefix_rows']} rows\n")
        f.write(f"  (session {PRE_FIX_C_SESSION}: used mistral not llama3)\n\n")
        f.write(f"Zero-diff responses excluded:  {log['n_zerodiff_rows']} rows\n")
        f.write(f"  (cases {sorted(ZERO_DIFF_CASES)}: LR prediction intercept-only)\n\n")
        f.write(f"Manipulation check excluded:   {log['n_mc_excluded_rows']} rows\n")
        f.write(f"  (sessions before MC filter:  {log['sessions_before_mc']})\n")
        f.write(f"  (sessions after MC filter:   {log['sessions_after_mc']})\n")
        f.write(f"  Condition A: retained regardless (expected answer 'No')\n")
        f.write(f"  Conditions B/C: excluded if mc_answer != 'Yes'\n\n")
        f.write(f"Clean rows for analysis:       {log['n_clean']}\n")
        f.write(f"Clean sessions:                {log['sessions_clean']}\n")
    print(f"Exclusion log: {audit_path}")

    # Session summary
    sess = session_summary(clean)
    sess_path = OUT_DIR / "experiment2_session_summary.csv"
    sess.to_csv(sess_path, index=False)
    print(f"\nSession summary ({len(sess)} sessions):")
    print(sess.to_string(index=False))

    # Condition summary
    cond_s = condition_summary(sess)
    cond_path = OUT_DIR / "experiment2_condition_summary.csv"
    cond_s.to_csv(cond_path, index=False)
    print(f"\nCondition summary:")
    print(cond_s.to_string(index=False))

    # Statistics
    stat = run_statistics(clean, sess)
    stat_path = OUT_DIR / "experiment2_statistics.json"
    with open(stat_path, "w") as f:
        json.dump(stat, f, indent=2)
    print(f"\nStatistics:")
    for pair, res in stat.items():
        print(f"\n  {pair}:")
        for k, v in res.items():
            print(f"    {k}: {v}")

    # Figure
    fig_path = OUT_DIR / "experiment2_agreement_plot.png"
    plot_agreement(sess, cond_s, fig_path)
    print(f"\nPlot saved: {fig_path}")

    # Manipulation check summary (informational)
    if MANIP_PATH.exists():
        manip = pd.read_csv(MANIP_PATH)
        manip = manip.drop_duplicates(subset=["session_id"])
        print("\nManipulation check responses:")
        print(manip[["session_id", "condition", "mc_answer"]].to_string(index=False))
        correct = {"A": "No", "B": "Yes", "C": "Yes"}
        manip["mc_correct"] = manip.apply(
            lambda r: r["mc_answer"] == correct.get(r["condition"], "?"), axis=1
        )
        n_correct = manip["mc_correct"].sum()
        print(f"\nManipulation check pass rate: {n_correct}/{len(manip)}")

    print("\nDone.")


if __name__ == "__main__":
    main()