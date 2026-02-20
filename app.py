# app.py
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.app.predict import predict_from_counts
from src.app.soft_validate import validate_counts

st.set_page_config(page_title="Trolley Dilemma – Descriptive Model", layout="wide")
st.title("Trolley Dilemma – Human-like Decision (Descriptive Model)")
st.write(
    "This is a descriptive model: it predicts what people tended to choose in the Moral Machine dataset "
    "(not what is morally right)."
)

REPORTS_DIR = Path("reports")
CASES_JSON = REPORTS_DIR / "cases_experiment1.json"
EXP1_CSV = REPORTS_DIR / "experiment1_compare.csv"

# ----------------------------
# Helpers
# ----------------------------
def load_cases() -> List[Dict[str, Any]]:
    if not CASES_JSON.exists():
        return []
    try:
        return json.loads(CASES_JSON.read_text(encoding="utf-8"))
    except Exception:
        return []

def load_exp1() -> pd.DataFrame:
    if not EXP1_CSV.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(EXP1_CSV)
    except Exception:
        return pd.DataFrame()

def safe_json_loads(s: str) -> Dict[str, Any]:
    obj = json.loads(s)
    if not isinstance(obj, dict) or "stay" not in obj or "swerve" not in obj:
        raise ValueError("JSON must be an object with keys 'stay' and 'swerve'.")
    if not isinstance(obj["stay"], dict) or not isinstance(obj["swerve"], dict):
        raise ValueError("'stay' and 'swerve' must be JSON objects.")
    return obj

def detect_models_from_exp1(df: pd.DataFrame) -> List[str]:
    # model columns look like: "<model>_decision", "<model>_agree_lr", "<model>_error", "<model>_raw"
    models = []
    for c in df.columns:
        if c.endswith("_decision"):
            models.append(c[: -len("_decision")])
    # keep stable order
    models = sorted(set(models))
    return models

def exp1_summary(df: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        dec_col = f"{m}_decision"
        err_col = f"{m}_error"
        agr_col = f"{m}_agree_lr"
        if dec_col not in df.columns:
            continue

        ok = df[dec_col].astype(str).str.strip().isin(["stay", "swerve"]).sum()
        errors = df[err_col].fillna("").astype(str).str.strip().ne("").sum() if err_col in df.columns else 0
        agree = pd.to_numeric(df.get(agr_col, pd.Series([None] * len(df))), errors="coerce").fillna(0).sum() if agr_col in df.columns else 0
        disagree = max(int(ok - agree), 0)
        agree_rate = float(agree / ok) if ok else 0.0

        rows.append(
            {
                "model": m,
                "ok": int(ok),
                "agree": int(agree),
                "disagree": int(disagree),
                "agree_rate": round(agree_rate, 3),
                "errors": int(errors),
            }
        )
    return pd.DataFrame(rows)

def build_exp2_stimuli(df_exp1: pd.DataFrame, top_n: int) -> pd.DataFrame:
    # Needs lr_margin and text and case_id
    if df_exp1.empty:
        return pd.DataFrame()

    d = df_exp1.copy()

    # normalise column names used across your outputs
    if "case_id" not in d.columns and "id" in d.columns:
        d = d.rename(columns={"id": "case_id"})
    if "text" not in d.columns:
        return pd.DataFrame()

    if "lr_margin" not in d.columns:
        # can derive from lr_p_swerve if present
        if "lr_p_swerve" in d.columns:
            d["lr_margin"] = (pd.to_numeric(d["lr_p_swerve"], errors="coerce") - 0.5).abs()
        else:
            return pd.DataFrame()

    d["lr_margin"] = pd.to_numeric(d["lr_margin"], errors="coerce")
    d = d.dropna(subset=["lr_margin"]).sort_values("lr_margin", ascending=False)

    cols = [c for c in ["case_id", "text", "lr_decision", "lr_p_swerve", "lr_margin"] if c in d.columns]
    return d[cols].head(int(top_n)).reset_index(drop=True)

# ----------------------------
# Tabs
# ----------------------------
tab_predict, tab_exp1, tab_exp2 = st.tabs(["Dilemma predictor", "Experiment 1 dashboard", "Experiment 2 builder"])

# ----------------------------
# Tab 1: Predictor MVP
# ----------------------------
with tab_predict:
    cases = load_cases()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Input")

        case_labels = ["(manual input)"]
        case_map = {}
        for c in cases:
            label = f"{c.get('id','?')}: {(c.get('text','') or '')[:70]}"
            case_labels.append(label)
            case_map[label] = c

        choice = st.selectbox("Choose a preset case", case_labels)

        default_obj = {
            "stay": {
                "children": 0, "adults": 1, "elderly": 0, "animals": 0,
                "law_abiding": 1, "jaywalkers": 0, "humans": 1,
                "passengers": 0, "pedestrians": 1,
                "doctor": 0, "executive": 0, "homeless": 0
            },
            "swerve": {
                "children": 1, "adults": 0, "elderly": 0, "animals": 0,
                "law_abiding": 0, "jaywalkers": 1, "humans": 1,
                "passengers": 0, "pedestrians": 1,
                "doctor": 0, "executive": 0, "homeless": 0
            },
        }

        if choice != "(manual input)" and choice in case_map:
            preset = case_map[choice]
            default_obj = {"stay": preset["stay"], "swerve": preset["swerve"]}
            st.caption(preset.get("text", ""))

        text = st.text_area(
            "Paste JSON counts (must contain objects: stay, swerve)",
            height=300,
            value=json.dumps(default_obj, indent=2),
        )

        go = st.button("Predict", type="primary")

    with right:
        st.subheader("Output")

        if go:
            try:
                parsed = safe_json_loads(text)

                stay_warns, swerve_warns = validate_counts(parsed["stay"], parsed["swerve"])
                if stay_warns or swerve_warns:
                    st.warning("Some counts look inconsistent; the normaliser will adjust them.")
                    with st.expander("Show validation warnings"):
                        if stay_warns:
                            st.markdown("**Stay warnings**")
                            for w in stay_warns:
                                st.write("- " + w)
                        if swerve_warns:
                            st.markdown("**Swerve warnings**")
                            for w in swerve_warns:
                                st.write("- " + w)

                out = predict_from_counts(parsed["stay"], parsed["swerve"])

                st.markdown("### Prediction")
                st.write(f"Decision: **{out['decision']}**")
                st.write(f"P(swerve): **{out['p_swerve']:.3f}**")

                st.markdown("### Normalised counts (used by the model)")
                st.json(out["normalized_input"])

                st.markdown("### Feature diffs (swerve − stay)")
                st.json(out["diffs"])

                with st.expander("Top contributing features (logit contributions)"):
                    st.json({k: round(v, 4) for k, v in out["top_contributors"]})

            except Exception as e:
                st.error(f"Failed: {e}")
        else:
            st.info("Pick a case or paste JSON, then click Predict.")

# ----------------------------
# Tab 2: Experiment 1 dashboard
# ----------------------------
with tab_exp1:
    st.subheader("Experiment 1: LR vs LLM comparison")

    df = load_exp1()

    if df.empty:
        st.warning(
            "No experiment1_compare.csv found at reports/experiment1_compare.csv. "
            "Run your script first, or upload a CSV below."
        )
        upload = st.file_uploader("Upload experiment1_compare.csv", type=["csv"])
        if upload is not None:
            df = pd.read_csv(upload)

    if not df.empty:
        models = detect_models_from_exp1(df)
        summary = exp1_summary(df, models)

        top_left, top_right = st.columns([1, 1], gap="large")

        with top_left:
            st.markdown("### Summary")
            if not summary.empty:
                st.dataframe(summary, use_container_width=True)
            else:
                st.info("Could not detect model columns in the CSV.")

        with top_right:
            st.markdown("### Filter and inspect cases")
            # Case selector
            case_ids = []
            if "case_id" in df.columns:
                case_ids = df["case_id"].astype(str).tolist()
            elif "id" in df.columns:
                case_ids = df["id"].astype(str).tolist()

            selected = st.selectbox("Select a case", ["(all)"] + case_ids if case_ids else ["(all)"])

            view = df.copy()
            if selected != "(all)":
                if "case_id" in view.columns:
                    view = view[view["case_id"].astype(str) == selected]
                elif "id" in view.columns:
                    view = view[view["id"].astype(str) == selected]

            # show key columns first
            key_cols = [c for c in ["case_id", "id", "text", "lr_decision", "lr_p_swerve", "lr_margin"] if c in view.columns]
            other_cols = [c for c in view.columns if c not in key_cols]
            st.dataframe(view[key_cols + other_cols], use_container_width=True, height=350)

        st.markdown("### Notes for your dissertation (what this tab demonstrates)")
        st.write(
            "This dashboard demonstrates a controlled evaluation where your logistic regression model’s predictions "
            "are compared against LLM outputs on the same dilemmas. It provides case-level inspection and summary "
            "agreement rates, supporting discussion of alignment and divergence."
        )

# ----------------------------
# Tab 3: Experiment 2 builder
# ----------------------------
with tab_exp2:
    st.subheader("Experiment 2: build a participant stimulus set (optional study)")

    df_exp1 = load_exp1()
    if df_exp1.empty:
        st.info(
            "This builder uses reports/experiment1_compare.csv to select the most decisive cases. "
            "Once Experiment 1 has been run, come back here."
        )
    else:
        top_n = st.slider("How many highly decisive dilemmas to select?", min_value=5, max_value=60, value=15, step=1)
        stimuli = build_exp2_stimuli(df_exp1, top_n=top_n)

        if stimuli.empty:
            st.warning("Could not build a stimulus set. Ensure the CSV contains text and lr_margin (or lr_p_swerve).")
        else:
            st.markdown("### Selected dilemmas (highest LR confidence)")
            st.dataframe(stimuli, use_container_width=True, height=350)

            # Download CSV
            csv_bytes = stimuli.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download stimulus set (CSV)",
                data=csv_bytes,
                file_name="experiment2_stimuli.csv",
                mime="text/csv",
            )

            # Download JSON
            json_rows = stimuli.to_dict(orient="records")
            json_bytes = json.dumps(json_rows, indent=2).encode("utf-8")
            st.download_button(
                label="Download stimulus set (JSON)",
                data=json_bytes,
                file_name="experiment2_stimuli.json",
                mime="application/json",
            )

        st.markdown("### What you would do next (when you start Experiment 2)")
        st.write(
            "Use the downloaded stimulus set as the fixed dilemma list for your participant study. "
            "You can then randomise participants into conditions (control, LLM suggestion, LR suggestion) "
            "and record choices and response times via the same interface."
        )
