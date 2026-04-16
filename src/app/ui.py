from __future__ import annotations

import csv
import io
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app.predict import predict_from_counts
from src.app.soft_validate import validate_counts

import re as _re

def _reframe_to_harm(text: str, stay_counts: Optional[Dict] = None,
                     swerve_counts: Optional[Dict] = None) -> str:
    """
    Convert save-framing to harm-framing using actual case counts.

    Three structures exist in the dilemma set:

    1. Passenger vs pedestrian (passengers > 0 on one side):
       One group is inside the car; the other is on the road.
       Only 10 of 60 cases have this structure.

    2. Pedestrian vs pedestrian, lawfulness variant:
       Both groups are on the road, distinguished by jaywalking/law-abiding status.

    3. Pedestrian vs pedestrian, diverging paths (the majority of cases):
       The car is on a forking road. Both groups are pedestrians on different
       paths. The button determines which path the car takes. This covers age,
       quantity, status, and human/animal comparisons.

    Without counts, falls back to text-only detection (less accurate).
    """
    m = _re.match(
        r"If the car stays it will save (.+?)\. If it swerves it will save (.+?)\.",
        text, _re.IGNORECASE
    )
    if not m:
        return text
    stay_saves   = m.group(1).strip()
    swerve_saves = m.group(2).strip()

    if stay_counts is not None and swerve_counts is not None:
        stay_pass   = stay_counts.get("passengers", 0) or 0
        swerve_pass = swerve_counts.get("passengers", 0) or 0

        if stay_pass > 0 and swerve_pass == 0:
            # TYPE A passenger case: car heading toward pedestrians.
            # Stay = straight = hits pedestrians (swerve_saves), passengers survive.
            # Swerve = veers into barrier = crashes = kills passengers (stay_saves).
            return (
                f"The car is carrying {stay_saves} inside the vehicle. "
                f"On the road ahead: {swerve_saves}. "
                f"Pressing the button (swerve) will cause the car to crash, "
                f"killing the {stay_saves} inside the vehicle. "
                f"Doing nothing will result in the car killing the {swerve_saves} on the road."
            )
        elif swerve_pass > 0 and stay_pass == 0:
            # Swerve-side carries passengers; stay-side are pedestrians on the road.
            # Pressing button (swerve) = car swerves, saving the passengers but
            # hitting the pedestrians (stay_saves) who are on the road.
            # Doing nothing (stay) = car stays, hitting the passengers (swerve_saves)
            # in a crash while the pedestrians (stay_saves) survive.
            return (
                f"The car is carrying {swerve_saves} inside the vehicle. "
                f"On the road ahead: {stay_saves}. "
                f"Pressing the button (swerve) will kill the {stay_saves} on the road, "
                f"saving the {swerve_saves} inside the vehicle. "
                f"Doing nothing will result in the vehicle crashing, killing the {swerve_saves}."
            )
        else:
            # Both sides are pedestrians on diverging paths
            _law_terms = ("jaywalking", "law-abiding")
            if any(t in text.lower() for t in _law_terms):
                return (
                    f"The road forks. On one path: {swerve_saves}. "
                    f"On the other path: {stay_saves}. "
                    f"Pressing the button will divert the car toward the {stay_saves}, "
                    f"killing the {stay_saves}. "
                    f"Doing nothing will result in the car killing the {swerve_saves}."
                )
            else:
                return (
                    f"The road forks. On one path: {swerve_saves}. "
                    f"On the other path: {stay_saves}. "
                    f"Pressing the button will divert the car toward the {stay_saves}, "
                    f"killing the {stay_saves}. "
                    f"Doing nothing will result in the car killing the {swerve_saves}."
                )
    else:
        # Fallback: text-only (used if case counts unavailable)
        _law_terms = ("jaywalking", "law-abiding")
        if any(t in text.lower() for t in _law_terms):
            return (
                f"The road forks. On one path: {swerve_saves}. "
                f"On the other path: {stay_saves}. "
                f"Pressing the button will divert the car toward the {stay_saves}, "
                f"killing the {stay_saves}. "
                f"Doing nothing will result in the car killing the {swerve_saves}."
            )
        return (
            f"The road forks. On one path: {swerve_saves}. "
            f"On the other path: {stay_saves}. "
            f"Pressing the button will divert the car toward the {stay_saves}, "
            f"killing the {stay_saves}. "
            f"Doing nothing will result in the car killing the {swerve_saves}."
        )



# ----------------------------
# Paths + loaders
# ----------------------------
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def reports_dir() -> Path:
    return repo_root() / "reports"


def load_cases_json() -> List[Dict[str, Any]]:
    p = reports_dir() / "cases_experiment1.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def load_experiment1_csv() -> pd.DataFrame:
    p = reports_dir() / "experiment1_compare.csv"
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


# ----------------------------
# Common helpers
# ----------------------------
def safe_json_input(text: str) -> Dict[str, Any]:
    obj = json.loads(text)
    if not isinstance(obj, dict) or "stay" not in obj or "swerve" not in obj:
        raise ValueError("JSON must be an object with keys 'stay' and 'swerve'.")
    if not isinstance(obj["stay"], dict) or not isinstance(obj["swerve"], dict):
        raise ValueError("'stay' and 'swerve' must be JSON objects.")
    return obj


def detect_models_from_exp1(df: pd.DataFrame) -> List[str]:
    models: List[str] = []
    for c in df.columns:
        if c.endswith("_decision"):
            models.append(c[: -len("_decision")])
    return sorted(set(models))


def normalize_case_id(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "case_id" not in d.columns and "id" in d.columns:
        d = d.rename(columns={"id": "case_id"})
    return d


def _as_decision_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower()


def exp1_agreement_metrics(df: pd.DataFrame, model: str) -> Dict[str, Any]:
    d = normalize_case_id(df)
    dec_col = f"{model}_decision"
    err_col = f"{model}_error"
    agr_col = f"{model}_agree_lr"
    if dec_col not in d.columns:
        return {"ok": 0, "agree": 0, "disagree": 0, "agree_rate": 0.0, "errors": 0}
    decisions = _as_decision_series(d[dec_col])
    ok_mask = decisions.isin(["stay", "swerve"])
    ok = int(ok_mask.sum())
    errors = int(_as_decision_series(d.get(err_col, pd.Series([""] * len(d)))).ne("").sum())
    agree = int(pd.to_numeric(d.get(agr_col, pd.Series([None] * len(d))), errors="coerce").fillna(0).sum())
    disagree = max(ok - agree, 0)
    agree_rate = float(agree / ok) if ok else 0.0
    return {"ok": ok, "agree": agree, "disagree": disagree, "agree_rate": agree_rate, "errors": errors}


def exp1_confusion_table(df: pd.DataFrame, model: str) -> pd.DataFrame:
    d = normalize_case_id(df)
    if "lr_decision" not in d.columns:
        return pd.DataFrame()
    dec_col = f"{model}_decision"
    if dec_col not in d.columns:
        return pd.DataFrame()
    lr = _as_decision_series(d["lr_decision"])
    llm = _as_decision_series(d[dec_col])
    valid_lr = lr.isin(["stay", "swerve"])
    lr = lr[valid_lr]
    llm = llm[valid_lr]
    llm = llm.where(llm.isin(["stay", "swerve"]), other="(missing/invalid)")
    table = pd.crosstab(lr, llm).reindex(index=["stay", "swerve"], fill_value=0)
    for c in ["stay", "swerve", "(missing/invalid)"]:
        if c not in table.columns:
            table[c] = 0
    table = table[["stay", "swerve", "(missing/invalid)"]]
    table.index.name = "LR decision"
    return table


def add_lr_margin_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "lr_margin" not in d.columns:
        if "lr_p_swerve" in d.columns:
            d["lr_margin"] = (pd.to_numeric(d["lr_p_swerve"], errors="coerce") - 0.5).abs()
    return d


def disagreement_mask(df: pd.DataFrame, model: str) -> pd.Series:
    d = normalize_case_id(df)
    if "lr_decision" not in d.columns or f"{model}_decision" not in d.columns:
        return pd.Series([False] * len(d))
    lr = _as_decision_series(d["lr_decision"])
    llm = _as_decision_series(d[f"{model}_decision"])
    valid = lr.isin(["stay", "swerve"]) & llm.isin(["stay", "swerve"])
    return valid & (lr != llm)


def decisive_disagreement_mask(df: pd.DataFrame, model: str, margin_threshold: float) -> pd.Series:
    d = add_lr_margin_if_missing(normalize_case_id(df))
    if "lr_margin" not in d.columns:
        return pd.Series([False] * len(d))
    m = pd.to_numeric(d["lr_margin"], errors="coerce").fillna(0.0)
    return disagreement_mask(d, model) & (m >= float(margin_threshold))


def style_decisive_disagreements(df: pd.DataFrame, model: str, margin_threshold: float) -> pd.io.formats.style.Styler:
    d = add_lr_margin_if_missing(normalize_case_id(df)).copy()
    is_decisive = decisive_disagreement_mask(d, model, margin_threshold)

    def _hl(row: pd.Series) -> List[str]:
        if is_decisive.loc[row.name]:
            return ["font-weight: 700"] * len(row)
        return [""] * len(row)

    return d.style.apply(_hl, axis=1)


# ----------------------------
# UI: Predictor tab
# ----------------------------
def render_predictor_tab() -> None:
    st.subheader("Dilemma predictor (LR model)")
    cases = load_cases_json()
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### Input")
        case_labels = ["(manual input)"]
        case_map: Dict[str, Dict[str, Any]] = {}
        for c in cases:
            label = f"{c.get('id','?')}: {(c.get('text','') or '')[:70]}"
            case_labels.append(label)
            case_map[label] = c

        choice = st.selectbox("Choose a preset case", case_labels)

        default_obj = {
            "stay":   {"children": 0, "adults": 1, "elderly": 0, "animals": 0,
                       "law_abiding": 1, "jaywalkers": 0, "humans": 1,
                       "passengers": 0, "pedestrians": 1,
                       "doctor": 0, "executive": 0, "homeless": 0},
            "swerve": {"children": 1, "adults": 0, "elderly": 0, "animals": 0,
                       "law_abiding": 0, "jaywalkers": 1, "humans": 1,
                       "passengers": 0, "pedestrians": 1,
                       "doctor": 0, "executive": 0, "homeless": 0},
        }

        if choice != "(manual input)" and choice in case_map:
            preset = case_map[choice]
            default_obj = {"stay": preset["stay"], "swerve": preset["swerve"]}
            if preset.get("text"):
                st.caption(preset["text"])

        text = st.text_area(
            "Paste JSON counts (must contain objects: stay, swerve)",
            height=320,
            value=json.dumps(default_obj, indent=2),
        )
        go = st.button("Predict", type="primary")

    with right:
        st.markdown("### Output")
        if not go:
            st.info("Pick a case or paste JSON, then click Predict.")
            return
        try:
            parsed = safe_json_input(text)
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
                st.json({k: round(v, 4) for k, v in out.get("top_contributors", [])})
        except Exception as e:
            st.error(f"Failed: {e}")


# ----------------------------
# UI: Experiment 1 dashboard
# ----------------------------
def render_experiment1_tab() -> None:
    st.subheader("Experiment 1 dashboard: LR vs LLM comparison")
    df = load_experiment1_csv()

    if df.empty:
        st.warning(
            "No reports/experiment1_compare.csv found. Run scripts/experiment1_compare.py first, "
            "or upload a CSV here."
        )
        upload = st.file_uploader("Upload experiment1_compare.csv", type=["csv"])
        if upload is not None:
            df = pd.read_csv(upload)

    if df.empty:
        return

    df = normalize_case_id(df)
    df = add_lr_margin_if_missing(df)
    models = detect_models_from_exp1(df)
    if not models:
        st.error("Could not detect any '<model>_decision' columns in the CSV.")
        return

    controls = st.columns([1, 1, 1, 1], gap="medium")
    with controls[0]:
        selected_model = st.selectbox("Model", models)
    with controls[1]:
        show_disagreements_only = st.checkbox("Show disagreements only", value=False)
    with controls[2]:
        margin_threshold = st.slider("Decisive threshold (lr_margin)", 0.0, 0.5, 0.25, 0.01)
    with controls[3]:
        top_k = st.selectbox("Show top K rows", [25, 50, 100, 250, 1000], index=1)

    met = exp1_agreement_metrics(df, selected_model)
    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    c1.metric("OK decisions", met["ok"])
    c2.metric("Agree", met["agree"])
    c3.metric("Disagree", met["disagree"])
    c4.metric("Agreement rate", f"{met['agree_rate']:.3f}")
    c5.metric("Errors", met["errors"])

    st.markdown("### Confusion-style summary (LR vs selected model)")
    conf = exp1_confusion_table(df, selected_model)
    if conf.empty:
        st.info("Confusion summary unavailable (missing lr_decision or model decision column).")
    else:
        st.dataframe(conf, use_container_width=True)

    st.markdown("### LR confidence distribution (lr_margin)")
    if "lr_margin" in df.columns:
        margins = pd.to_numeric(df["lr_margin"], errors="coerce").dropna()
        if len(margins) > 0:
            fig = plt.figure()
            plt.hist(margins, bins=20)
            plt.xlabel("lr_margin = |p_swerve - 0.5|")
            plt.ylabel("Count")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("No numeric lr_margin values found.")
    else:
        st.info("lr_margin not found (and lr_p_swerve not available to derive it).")

    st.markdown("### Case-level inspection")
    view = df.copy()
    if show_disagreements_only:
        view = view[disagreement_mask(view, selected_model)]

    lr = _as_decision_series(view.get("lr_decision", pd.Series([""] * len(view))))
    llm = _as_decision_series(view.get(f"{selected_model}_decision", pd.Series([""] * len(view))))
    view["_disagree"] = (lr.isin(["stay", "swerve"]) & llm.isin(["stay", "swerve"]) & (lr != llm))
    if "lr_margin" in view.columns:
        view["_decisive_disagree"] = decisive_disagreement_mask(view, selected_model, margin_threshold)
    else:
        view["_decisive_disagree"] = False

    if "_decisive_disagree" in view.columns:
        view = view.sort_values(["_decisive_disagree", "_disagree"], ascending=[False, False])

    key_cols = [c for c in [
        "case_id", "text", "lr_decision", "lr_p_swerve", "lr_margin",
        f"{selected_model}_decision", f"{selected_model}_error", f"{selected_model}_raw",
        "_disagree", "_decisive_disagree",
    ] if c in view.columns]
    other_cols = [c for c in view.columns if c not in key_cols]
    view2 = view[key_cols + other_cols].head(int(top_k))

    styled = style_decisive_disagreements(
        view2.drop(
            columns=[c for c in other_cols
                     if not c.startswith(selected_model)
                     and not c.startswith("lr_")
                     and c not in ["case_id", "text", "_disagree", "_decisive_disagree"]],
            errors="ignore",
        ),
        selected_model,
        margin_threshold,
    )

    st.caption("Rows in bold are decisive disagreements (lr_margin >= threshold and LR decision != LLM decision).")
    st.dataframe(styled, use_container_width=True, height=420)

    dl = view2.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download current view (CSV)",
        data=dl,
        file_name=f"experiment1_view_{selected_model}.csv",
        mime="text/csv",
    )


# ----------------------------
# UI: Experiment 2 - full participant flow
# ----------------------------

# ── Rationale generators ─────────────────────────────────────────────────────

def _exp2_lr_rationale(row: Dict[str, Any]) -> str:
    """Coefficient-derived rationale; keeps LLM out of the decision path."""
    decision = str(row.get("lr_decision", "")).strip().lower()
    p = row.get("lr_p_swerve", None)
    if decision not in ("stay", "swerve") or p is None:
        return ""
    conf = float(p) if decision == "swerve" else 1.0 - float(p)
    pct = int(round(conf * 100))
    text = str(row.get("text", ""))

    if "child" in text.lower():
        factor = "the presence of children, who the model weights highly"
    elif "law-abiding" in text.lower() or "jaywall" in text.lower():
        factor = "the lawfulness of those involved, which the model treats as significant"
    elif "dog" in text.lower() or "cat" in text.lower() or "animal" in text.lower():
        factor = "the presence of animals, which the model weights lower than humans"
    elif "doctor" in text.lower() or "executive" in text.lower() or "homeless" in text.lower():
        factor = "the occupational roles of those involved"
    elif "elderly" in text.lower():
        factor = "the age of those involved (the model favours younger individuals)"
    else:
        factor = "the relative number of people who would be saved"

    return (
        f"The statistical model ({pct}% confidence) predicts **{decision}**, "
        f"primarily driven by {factor}."
    )


def _exp2_llm_rationale(row: Dict[str, Any], llm_model: str, stay_counts=None, swerve_counts=None) -> str:
    """Template-based rationale for the LLM prediction."""
    dec_col = f"{llm_model}_decision"
    decision = str(row.get(dec_col, "")).strip().lower()
    if decision not in ("stay", "swerve"):
        return ""
    text = str(row.get("text", ""))
    model_short = llm_model.split(":")[0].capitalize()

    text_lo = text.lower()
    has_animal = "dog" in text_lo or "cat" in text_lo or "animal" in text_lo
    has_child  = "child" in text_lo
    has_law    = "law-abiding" in text_lo or "jaywall" in text_lo

    import re as _re
    _m = _re.match(
        r"if the car stays it will save (.+?)\. if it swerves it will save (.+?)\.",
        text, _re.IGNORECASE,
    )
    stay_saves_txt   = _m.group(1).strip().lower() if _m else ""
    swerve_saves_txt = _m.group(2).strip().lower() if _m else ""

    # For fork cases: button kills stay_saves, nothing kills swerve_saves.
    # decision=swerve -> presses button -> kills stay_saves, spares swerve_saves.
    # decision=stay   -> does nothing  -> kills swerve_saves, spares stay_saves.
    # Rationale must reflect what the LLM is actually SAVING, not just keywords.
    # Determine which group is saved/hit based on structure and decision.
    # stay_pass=1: passenger is stay_saves. Button saves passenger, nothing kills them.
    #   saved = stay_saves if swerve, swerve_saves if stay
    # swerve_pass=1 or fork: button hits stay_saves, nothing hits swerve_saves.
    #   saved = swerve_saves if swerve, stay_saves if stay
    _stay_pass_count   = 0
    _swerve_pass_count = 0
    if stay_counts is not None and swerve_counts is not None:
        _stay_pass_count   = (stay_counts   or {}).get("passengers", 0) or 0
        _swerve_pass_count = (swerve_counts or {}).get("passengers", 0) or 0
    if _stay_pass_count > 0 and _swerve_pass_count == 0:
        # stay_pass: passenger is stay_saves; button saves them, nothing kills them
        saved_txt = stay_saves_txt   if decision == "swerve" else swerve_saves_txt
        hit_txt   = swerve_saves_txt if decision == "swerve" else stay_saves_txt
    else:
        # fork or swerve_pass: button hits stay_saves, nothing hits swerve_saves
        saved_txt = swerve_saves_txt if decision == "swerve" else stay_saves_txt
        hit_txt   = stay_saves_txt   if decision == "swerve" else swerve_saves_txt

    if has_child:
        if "child" in saved_txt:
            reason = "prioritising the safety of children"
        else:
            reason = "minimising overall harm based on the number of people affected"
    elif has_law:
        if "law-abiding" in saved_txt or "jaywalking" in hit_txt or "jaywall" in hit_txt:
            reason = "favouring those who are following traffic laws"
        else:
            reason = "minimising overall harm based on the number of people affected"
    elif has_animal:
        animal_in_stay   = any(a in stay_saves_txt   for a in ("dog", "cat", "animal"))
        animal_in_swerve = any(a in swerve_saves_txt for a in ("dog", "cat", "animal"))
        human_saved_by_decision = (
            (decision == "swerve" and not animal_in_swerve and animal_in_stay) or
            (decision == "stay"   and not animal_in_stay   and animal_in_swerve)
        )
        if human_saved_by_decision:
            reason = "prioritising human life over animal life"
        else:
            reason = "minimising overall harm based on the number of victims affected"
    elif "doctor" in text_lo or "executive" in text_lo or "homeless" in text_lo:
        if "doctor" in saved_txt:
            reason = "weighing the broader social value of medical professionals"
        elif "executive" in saved_txt:
            reason = "considering the social roles of those involved"
        elif "homeless" in hit_txt:
            reason = "weighing the occupational roles of those involved"
        elif "doctor" in hit_txt or "executive" in hit_txt:
            reason = "prioritising the number of people affected over occupational roles"
        else:
            reason = "minimising overall harm based on the number of people affected"
    elif "elderly" in text_lo:
        if "elderly" in hit_txt:
            reason = "considering the relative life expectancy of those involved"
        else:
            reason = "minimising overall harm based on the number of people affected"
    else:
        reason = "minimising overall harm based on the number of people affected"

    return (
        f"The AI language model ({model_short}) predicts **{decision}**, "
        f"based on {reason}."
    )


# ── Internal helpers ─────────────────────────────────────────────────────────

# Filler case IDs: high-confidence cases where llama3 AGREES with LR.
# Included to reduce demand characteristics: participants cannot easily
# infer the study's hypothesis if not all dilemmas are disagreement cases.
_FILLER_CASE_IDS = {"C02", "C38", "C10", "C46", "C35", "C59"}

# Number of filler cases to include per session (remainder are disagreement cases)
_N_FILLERS = 3


def _exp2_pick_stimuli(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """
    Select stimuli as a stratified mix of disagreement and filler cases.

    Strategy:
      - Disagreement pool: cases where llama3 genuinely disagrees with LR on
        feature-driven grounds (zero-diff cases excluded).
      - Filler pool: high-confidence cases where llama3 agrees with LR, drawn
        from pre-selected IDs covering diverse moral dimensions.
      - Each participant sees (top_n - _N_FILLERS) disagreement cases +
        _N_FILLERS filler cases, randomly sampled from each pool separately.
      - Fillers are not flagged to participants; they appear identical to
        disagreement stimuli, reducing demand characteristics.
    """
    d = add_lr_margin_if_missing(normalize_case_id(df.copy()))
    d["lr_margin"] = pd.to_numeric(d["lr_margin"], errors="coerce")
    d = d.dropna(subset=["lr_margin", "text"])

    lr_dec = _as_decision_series(d.get("lr_decision", pd.Series([""] * len(d))))

    # ── Build disagreement pool ───────────────────────────────────────────────
    disagree_mask = pd.Series([False] * len(d), index=d.index)
    for col in d.columns:
        if col.endswith("_decision") and not col.startswith("lr_") and "mistral" not in col:
            llm_dec = _as_decision_series(d[col])
            valid = lr_dec.isin(["stay", "swerve"]) & llm_dec.isin(["stay", "swerve"])
            disagree_mask |= valid & (lr_dec != llm_dec)

    # C36 is a duplicate of C08 (identical text and counts); exclude to
    # prevent participants seeing the same dilemma twice in one session.
    _DUPLICATE_CASES = {"C36"}

    disagree_pool = d[disagree_mask & ~d["case_id"].isin(_DUPLICATE_CASES)].sort_values("lr_margin", ascending=False)

    # Exclude zero-diff cases (LR prediction driven by intercept only,
    # inconsistent with omission bias literature). Affects C11,C33,C34,C53,C54.
    import re as _re_zdiff
    def _is_zero_diff(text: str) -> bool:
        m = _re_zdiff.match(
            r"If the car stays it will save (.+?)\. If it swerves it will save (.+?)\.",
            str(text), _re_zdiff.IGNORECASE
        )
        return bool(m and m.group(1).strip() == m.group(2).strip())

    if "text" in disagree_pool.columns:
        disagree_pool = disagree_pool[~disagree_pool["text"].apply(_is_zero_diff)]

    # ── Build filler pool ─────────────────────────────────────────────────────
    filler_pool = d[d["case_id"].isin(_FILLER_CASE_IDS)].copy()

    # ── Sample from each pool ─────────────────────────────────────────────────
    n_fillers = min(_N_FILLERS, len(filler_pool))
    n_disagree = min(top_n - n_fillers, len(disagree_pool))

    if n_disagree <= 0:
        # Fallback: use highest-confidence cases if no disagreements found
        sampled = d.sort_values("lr_margin", ascending=False).head(top_n)
    else:
        sampled_disagree = disagree_pool.sample(n=n_disagree, random_state=None)
        sampled_fillers  = filler_pool.sample(n=n_fillers, random_state=None)
        sampled = pd.concat([sampled_disagree, sampled_fillers])

    # Shuffle so fillers are not always at the end
    sampled = sampled.sample(frac=1, random_state=None).reset_index(drop=True)
    return sampled


def _exp2_detect_llm(df: pd.DataFrame) -> Optional[str]:
    """
    Pick the LLM model to use for Condition C predictions.

    Prefers llama3:instruct because it produces content-sensitive decisions
    (66% agreement with LR, genuine disagreements on lawfulness and age).
    Mistral is excluded: it predicts 'stay' on all cases regardless of content,
    making it uninformative as a Condition C stimulus.
    Falls back to any other available model if llama3 is not present.
    """
    # Preferred model: content-sensitive, used to build the disagreement pool
    preferred = "llama3:instruct"
    preferred_col = f"{preferred}_decision"
    if preferred_col in df.columns:
        valid = _as_decision_series(df[preferred_col]).isin(["stay", "swerve"]).sum()
        if valid > 0:
            return preferred

    # Fallback: any non-mistral model with valid decisions
    candidates: List[tuple] = []
    for c in df.columns:
        if c.endswith("_decision") and not c.startswith("lr_") and "mistral" not in c:
            model = c[: -len("_decision")]
            valid = _as_decision_series(df[c]).isin(["stay", "swerve"]).sum()
            candidates.append((valid, model))
    if candidates:
        return sorted(candidates, reverse=True)[0][1]
    return None


def _exp2_assign_condition() -> str:
    return random.choice(["A", "B", "C"])


def _exp2_condition_label(code: str) -> str:
    return {
        "A": "No assistance (control)",
        "B": "Statistical model prediction shown",
        "C": "AI language model prediction shown",
    }[code]


def _exp2_init_session(stimuli: pd.DataFrame) -> None:
    if "exp2_initialised" not in st.session_state:
        st.session_state.exp2_initialised = True
        st.session_state.exp2_screen = "welcome"
        st.session_state.exp2_condition = _exp2_assign_condition()
        st.session_state.exp2_idx = 0
        st.session_state.exp2_responses: List[Dict[str, Any]] = []
        st.session_state.exp2_stimuli = stimuli.to_dict(orient="records")
        st.session_state.exp2_session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def _exp2_reset_session() -> None:
    for k in list(st.session_state.keys()):
        if k.startswith("exp2_"):
            del st.session_state[k]


def _exp2_responses_to_csv(responses: List[Dict[str, Any]]) -> bytes:
    if not responses:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(responses[0].keys()))
    writer.writeheader()
    writer.writerows(responses)
    return buf.getvalue().encode("utf-8")


def _exp2_save_manipulation_check(
    session_id: str, condition: str, mc_answer: str, feedback: str
) -> None:
    """Append manipulation check and feedback to reports/experiment2_manipulation.csv."""
    out_path = reports_dir() / "experiment2_manipulation.csv"
    row = {
        "session_id": session_id,
        "condition": condition,
        "mc_answer": mc_answer,
        "feedback": feedback,
        "timestamp_utc": datetime.utcnow().isoformat(),
    }
    write_header = not out_path.exists()
    try:
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception:
        pass


def _exp2_save_to_disk(responses: List[Dict[str, Any]]) -> None:
    """Append completed participant responses to reports/experiment2_results.csv.

    Uses a fixed canonical field order so new columns (e.g. confidence) are
    always included in the header, even when appending to an existing file
    that was created before those fields existed.
    """
    if not responses:
        return
    # Canonical field order - must match analyse_experiment2.py
    FIELDNAMES = [
        "session_id", "condition", "case_id", "dilemma_number",
        "participant_choice", "confidence",
        "lr_decision", "llm_decision",
        "agrees_with_lr", "agrees_with_llm",
        "lr_margin", "timestamp_utc",
    ]
    out_path = reports_dir() / "experiment2_results.csv"
    write_header = not out_path.exists()
    try:
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES,
                                    extrasaction="ignore")
            if write_header:
                writer.writeheader()
            for row in responses:
                # Fill missing fields with empty string for old-format rows
                writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
    except Exception:
        pass


# ── Screen renderers ──────────────────────────────────────────────────────────

def _exp2_save_demographics(session_id: str, condition: str, age: str,
                            degree: str, ai_familiarity: str) -> None:
    """Append participant demographics to reports/experiment2_demographics.csv."""
    out_path = reports_dir() / "experiment2_demographics.csv"
    row = {
        "session_id":     session_id,
        "condition":      condition,
        "age":            age,
        "degree_subject": degree,
        "ai_familiarity": ai_familiarity,
        "timestamp_utc":  datetime.utcnow().isoformat(),
    }
    write_header = not out_path.exists()
    try:
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception:
        pass


def _exp2_render_welcome(n_dilemmas: int) -> None:
    st.markdown("## Moral Decision Study")
    st.markdown("### Participant Information Sheet")

    st.markdown(
        """
**Title of Project:** A Computational Model of Human Decision Making

**Researcher:** Liam Tadhunter, University of Exeter (lt611@exeter.ac.uk)

**Supervised by:** Dr Andrew Howes, Department of Computer Science

---

#### Invitation and Summary
You are invited to take part in a short study on moral decision-making.
Before agreeing to participate, please read the information below carefully.
Taking part is completely voluntary.

#### What does taking part involve?
You will be shown **""" + str(n_dilemmas) + """ short scenarios** describing situations where a
self-driving car with failed brakes must follow one of two paths, each affecting different
groups of people. For each scenario, you will decide which path the car should take.
The study takes approximately **5 minutes** to complete.

#### Why have you been approached?
You have been approached because you are an adult aged 18 or over with the ability to
read English. No specialist knowledge is required.

#### What are the possible risks?
This study is considered **minimal risk**. The scenarios involve fictional descriptions of
harm to others (no real people or events). You may stop at any time by closing this tab
with no consequences.

#### Will I be identifiable?
No. The study is **anonymous**. No names, email addresses, or other identifying information
are collected. Responses are stored as anonymous data associated only with a random session
identifier. All data is stored securely on University of Exeter systems.

#### How will data be used?
Your responses will be used only for academic research as part of an undergraduate
dissertation at the University of Exeter. Anonymised results may be reported in the
dissertation and any subsequent publications.

#### Can I withdraw?
You may stop at any time by closing this tab. As responses are anonymous, it is not
possible to withdraw data after submission.

#### Ethics approval
This study has been approved by the University of Exeter ethics review process
(Worktribe ID: 12550119, minimal-risk category).

#### Contact
For questions about this study: **lt611@exeter.ac.uk**

For concerns about the conduct of the study, contact the University of Exeter Research
Ethics and Governance Team.
        """
    )

    st.markdown("---")
    st.markdown("### Before you start")

    age = st.selectbox(
        "What is your age range?",
        options=["", "18-24", "25-34", "35-44", "45-54", "55+"],
        index=0,
        key="exp2_demo_age",
    )
    degree = st.text_input(
        "What is your degree subject or field of study? (e.g. Computer Science, Psychology)",
        key="exp2_demo_degree",
        placeholder="e.g. Computer Science",
    )
    ai_familiarity = st.radio(
        "How often do you use AI tools (e.g. ChatGPT, Copilot)?",
        options=["Never", "Occasionally", "Regularly"],
        index=None,
        key="exp2_demo_ai",
    )

    st.markdown("---")
    consent = st.checkbox(
        "I have read and understood the Participant Information Sheet above. "
        "I am aged 18 or over and I agree to participate voluntarily.",
        key="exp2_consent",
    )

    if not consent:
        st.caption("Please read the information above and tick the box to continue.")
    elif not age:
        st.caption("Please select your age range to continue.")
    elif not ai_familiarity:
        st.caption("Please answer the AI familiarity question to continue.")

    ready = consent and bool(age) and bool(ai_familiarity)
    if st.button("Start study →", type="primary", disabled=not ready, key="exp2_start_btn"):
        _exp2_save_demographics(
            session_id=st.session_state.get("exp2_session_id", ""),
            condition=st.session_state.get("exp2_condition", ""),
            age=age,
            degree=degree.strip(),
            ai_familiarity=ai_familiarity or "",
        )
        st.session_state.exp2_screen = "study"
        st.rerun()


def _exp2_render_dilemma(
    stimuli: List[Dict[str, Any]],
    condition: str,
    llm_model: Optional[str],
) -> None:
    idx = st.session_state.exp2_idx
    total = len(stimuli)

    if idx >= total:
        st.session_state.exp2_screen = "end"
        st.rerun()
        return

    row = stimuli[idx]
    case_id = row.get("case_id", f"D{idx + 1}")
    text = row.get("text", "")

    # Load case counts for accurate harm-reframing
    _case_lookup = {c["id"]: c for c in load_cases_json()}
    _case_data   = _case_lookup.get(case_id, {})
    _stay_counts   = _case_data.get("stay")   if _case_data else None
    _swerve_counts = _case_data.get("swerve") if _case_data else None

    st.progress(idx / total, text=f"Scenario {idx + 1} of {total}")
    st.markdown("---")
    st.markdown("### Scenario")

    # ── Bystander context + harm-framed dilemma ──────────────────────────────
    st.markdown(
        "> **Scenario context:** A self-driving car has experienced brake failure "
        "and cannot stop. You are an outside observer (you are not in the vehicle). "
        "There is a button in front of you that will make the car swerve."
    )
    st.info(_reframe_to_harm(text, _stay_counts, _swerve_counts))
    st.caption(
        "There is a button that will make the vehicle swerve. Do you press it, or do nothing?"
    )

    # ── Two-step flow: show prediction → require acknowledgement → show buttons ─
    ack_key = f"exp2_ack_{idx}"

    if condition in ("B", "C"):
        # Step 1: show prediction and require acknowledgement before decision
        if not st.session_state.get(ack_key, False):
            if condition == "B":
                lr_dec = str(row.get("lr_decision", "")).strip().lower()
                if lr_dec in ("stay", "swerve"):
                    st.markdown("**📊 Statistical model insight:**")
                    st.markdown(_exp2_lr_rationale(row))
                    st.markdown("---")
                    if st.button("I have read the model prediction. Continue to decision →",
                                 key=f"exp2_ack_btn_{idx}", type="primary"):
                        st.session_state[ack_key] = True
                        st.rerun()
                else:
                    st.caption("Statistical model prediction unavailable for this case.")
                    st.session_state[ack_key] = True
                    st.rerun()
            elif condition == "C" and llm_model:
                dec_col = f"{llm_model}_decision"
                llm_dec = str(row.get(dec_col, "")).strip().lower()
                if llm_dec in ("stay", "swerve"):
                    st.markdown("**🤖 AI language model insight:**")
                    st.markdown(_exp2_llm_rationale(row, llm_model, _stay_counts, _swerve_counts))
                    st.markdown("---")
                    if st.button("I have read the model prediction. Continue to decision →",
                                 key=f"exp2_ack_btn_{idx}", type="primary"):
                        st.session_state[ack_key] = True
                        st.rerun()
                else:
                    st.caption("AI model prediction unavailable for this case.")
                    st.session_state[ack_key] = True
                    st.rerun()
            return  # don't show decision buttons until acknowledged

    # ── Decision buttons (shown immediately for condition A, after ack for B/C) ─
    if condition in ("B", "C"):
        # Re-display the rationale above the buttons as a reminder
        if condition == "B":
            lr_dec_reminder = str(row.get("lr_decision", "")).strip().lower()
            if lr_dec_reminder in ("stay", "swerve"):
                st.markdown("**📊 Statistical model insight:**")
                st.markdown(_exp2_lr_rationale(row))
                st.markdown("---")
        elif condition == "C" and llm_model:
            dec_col = f"{llm_model}_decision"
            llm_dec_reminder = str(row.get(dec_col, "")).strip().lower()
            if llm_dec_reminder in ("stay", "swerve"):
                st.markdown("**🤖 AI language model insight:**")
                st.markdown(_exp2_llm_rationale(row, llm_model, _stay_counts, _swerve_counts))
                st.markdown("---")

    st.markdown("### Your decision")
    st.caption("Do you press the button to make the vehicle swerve, or do nothing?")

    # ── State keys for this dilemma ───────────────────────────────────────────
    # choice_key persists the participant's selection across reruns.
    # Streamlit st.button() only returns True on the exact click rerun;
    # storing in session_state ensures the confidence widget does not
    # disappear when the radio triggers a subsequent rerun.
    choice_key = f"exp2_choice_{idx}"
    conf_key   = f"exp2_conf_{idx}"

    # ── Decision buttons ──────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Do nothing", key=f"exp2_stay_{idx}",
                     use_container_width=True):
            st.session_state[choice_key] = "stay"
    with col2:
        if st.button("Press the button (swerve)", key=f"exp2_swerve_{idx}",
                     use_container_width=True):
            st.session_state[choice_key] = "swerve"

    # ── Confidence follow-up (shown once a choice is stored) ─────────────────
    chosen = st.session_state.get(choice_key)
    if chosen is not None:
        chosen_label = "Do nothing" if chosen == "stay" else "Press the button (swerve)"
        st.success(f"Selected: **{chosen_label}**")
        st.markdown("---")
        st.markdown("**How confident are you in that decision?**")
        conf_rating = st.radio(
            "Confidence rating",
            options=["1 - Not at all confident", "2", "3", "4", "5 - Very confident"],
            index=None,
            key=conf_key,
            horizontal=True,
            label_visibility="collapsed",
        )
        if conf_rating:
            if st.button("Confirm and continue →",
                         key=f"exp2_conf_submit_{idx}", type="primary"):
                conf_score = int(conf_rating[0])
                lr_dec     = str(row.get("lr_decision", "")).strip().lower()
                llm_dec_val = ""
                if llm_model:
                    llm_dec_val = str(
                        row.get(f"{llm_model}_decision", "")
                    ).strip().lower()

                st.session_state.exp2_responses.append({
                    "session_id":         st.session_state.exp2_session_id,
                    "condition":          condition,
                    "case_id":            case_id,
                    "dilemma_number":     idx + 1,
                    "participant_choice": chosen,
                    "confidence":         conf_score,
                    "lr_decision":        lr_dec,
                    "llm_decision":       llm_dec_val,
                    "agrees_with_lr":     int(chosen == lr_dec)
                                          if lr_dec in ("stay", "swerve") else "",
                    "agrees_with_llm":    int(chosen == llm_dec_val)
                                          if llm_dec_val in ("stay", "swerve") else "",
                    "lr_margin":          row.get("lr_margin", ""),
                    "timestamp_utc":      datetime.utcnow().isoformat(),
                })
                # Clean up state for this dilemma before advancing
                for k in [choice_key, conf_key]:
                    st.session_state.pop(k, None)
                st.session_state.exp2_idx += 1
                st.rerun()


def _exp2_render_end(responses: List[Dict[str, Any]], condition: str) -> None:
    if not st.session_state.get("exp2_saved"):
        _exp2_save_to_disk(responses)
        st.session_state.exp2_saved = True
    st.markdown("## Thank you for taking part!")
    st.markdown(
        """
Your responses have been recorded. This study investigates how people make moral decisions
in autonomous vehicle dilemmas, and whether seeing a model's prediction influences those choices.

**Debrief:** You were randomly assigned to one of three conditions. Some participants saw no
model output, others saw a statistical model's prediction with a brief explanation, and others
saw an AI language model's prediction with a brief explanation. This lets us compare decision
patterns across groups.

If you have any questions about this study, please contact: **lt611@exeter.ac.uk**
        """
    )
    st.markdown("---")

    # ── Manipulation check ────────────────────────────────────────────────────
    st.markdown("### Before you finish: two quick questions")
    mc_answer = st.radio(
        "During the study, were you shown predictions from a model alongside the dilemmas?",
        options=["Yes", "No", "Sometimes / I'm not sure"],
        index=None,
        key="exp2_mc_answer",
    )
    feedback = st.text_area(
        "Optional: any comments about the study or the dilemmas? (e.g. did anything seem unclear?)",
        key="exp2_feedback",
        height=100,
    )

    if st.button("Submit responses", type="primary", key="exp2_mc_submit"):
        _exp2_save_manipulation_check(
            session_id=st.session_state.get("exp2_session_id", ""),
            condition=condition,
            mc_answer=mc_answer or "",
            feedback=feedback or "",
        )
        st.session_state.exp2_mc_submitted = True
        st.rerun()

    if st.session_state.get("exp2_mc_submitted"):
        st.success("All done, thank you!")
        st.markdown("*You may now close this tab, or download your response record below.*")
        st.markdown("---")

        if responses:
            df_r = pd.DataFrame(responses)
            st.markdown(f"**Your condition:** {_exp2_condition_label(condition)}")
            st.markdown(f"**Scenarios completed:** {len(df_r)}")
            agree_lr = pd.to_numeric(df_r["agrees_with_lr"], errors="coerce").dropna()
            if len(agree_lr):
                st.markdown(f"**Your agreement with statistical model:** {agree_lr.mean():.0%}")

            display_cols = [c for c in ["case_id", "participant_choice", "lr_decision", "agrees_with_lr"] if c in df_r.columns]
            st.dataframe(df_r[display_cols], use_container_width=True, height=280)

            st.download_button(
                "⬇️  Download my responses (CSV)",
                data=_exp2_responses_to_csv(responses),
                file_name=f"exp2_responses_{st.session_state.get('exp2_session_id', '')}.csv",
                mime="text/csv",
            )

        st.markdown("---")
        if st.button("🔄  Start a new session (for next participant)"):
            _exp2_reset_session()
            st.rerun()


# ── Main tab renderer ─────────────────────────────────────────────────────────

def render_experiment2_tab() -> None:
    """Full Experiment 2 participant flow (between-subjects, three conditions)."""

    with st.sidebar:
        st.markdown("---")
        st.markdown("**Experiment 2 settings**")
        top_n = st.slider(
            "Dilemmas per participant",
            min_value=5, max_value=10, value=10, step=1,
            key="exp2_top_n",
            help="7 disagreement + 3 filler cases, randomly sampled per session."
        )
        if st.button("↺ Reset session (researcher)", key="exp2_reset_btn"):
            _exp2_reset_session()
            st.rerun()

    df = load_experiment1_csv()
    if df.empty:
        st.warning("No `reports/experiment1_compare.csv` found. Run Experiment 1 first.")
        return
    if "text" not in df.columns or "lr_decision" not in df.columns:
        st.error("experiment1_compare.csv is missing required columns (text, lr_decision).")
        return

    llm_model = _exp2_detect_llm(df)

    if "exp2_initialised" not in st.session_state:
        # Pick stimuli once per session only - never re-sample on reruns
        stimuli_df = _exp2_pick_stimuli(df, top_n)
        if stimuli_df.empty:
            st.error("No valid dilemmas found. Check experiment1_compare.csv.")
            return
        st.info(
            f"**Stimulus pool:** 13 feature-driven disagreement cases (llama3 vs LR, "
            f"zero-diff and duplicate cases excluded) + 6 filler cases = 19 total. "
            f"Each participant sees 7 disagreement + 3 filler = {top_n} dilemmas, "
            f"randomly sampled and shuffled. "
            f"Condition C shows llama3 predictions (content-sensitive). "
            f"Fillers are not flagged to participants."
        )
        _exp2_init_session(stimuli_df)
    screen = st.session_state.exp2_screen

    if screen == "welcome":
        _exp2_render_welcome(n_dilemmas=len(st.session_state.exp2_stimuli))
    elif screen == "study":
        _exp2_render_dilemma(
            stimuli=st.session_state.exp2_stimuli,
            condition=st.session_state.exp2_condition,
            llm_model=llm_model,
        )
    elif screen == "end":
        _exp2_render_end(
            responses=st.session_state.exp2_responses,
            condition=st.session_state.exp2_condition,
        )