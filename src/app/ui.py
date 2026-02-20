from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.app.predict import predict_from_counts
from src.app.soft_validate import validate_counts


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_cases() -> List[Dict[str, Any]]:
    # expects your generated JSON: [{"id","text","stay","swerve"}, ...]
    p = _repo_root() / "reports" / "cases_experiment1.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def _default_template() -> Dict[str, Any]:
    return {
        "stay": {
            "children": 0, "adults": 1, "elderly": 0, "animals": 0,
            "law_abiding": 1, "jaywalkers": 0, "humans": 1,
            "passengers": 0, "pedestrians": 1,
            "doctor": 0, "executive": 0, "homeless": 0
        },
        "swerve": {
            "children": 0, "adults": 3, "elderly": 0, "animals": 0,
            "law_abiding": 3, "jaywalkers": 0, "humans": 3,
            "passengers": 0, "pedestrians": 3,
            "doctor": 0, "executive": 0, "homeless": 0
        }
    }


def main() -> None:
    st.set_page_config(
        page_title="Trolley Dilemma – Human-like Decision (Descriptive Model)",
        layout="centered",
    )

    st.title("Trolley Dilemma – Human-like Decision (Descriptive Model)")
    st.write(
        "This demo predicts what people tended to choose in the Moral Machine dataset. "
        "It does not say what is morally right."
    )

    cases = _load_cases()
    st.subheader("Choose a preset case (or manual input)")

    preset_json: Optional[Dict[str, Any]] = None
    preset_text: str = ""

    if cases:
        labels = [f"{c['id']}: {c.get('text','')}" for c in cases]
        idx = st.selectbox("Preset cases", range(len(cases)), format_func=lambda i: labels[i])
        chosen = cases[idx]
        preset_text = chosen.get("text", "")
        preset_json = {"stay": chosen["stay"], "swerve": chosen["swerve"]}
        if preset_text:
            st.caption(preset_text)
    else:
        st.info("No presets found. Create reports/cases_experiment1.json to enable case selection.")

    st.subheader("Paste JSON counts (must contain objects: stay, swerve)")

    initial = preset_json if preset_json is not None else _default_template()
    text = st.text_area(
        "JSON input",
        height=320,
        value=json.dumps(initial, indent=2),
    )

    go = st.button("Predict", type="primary")

    if not go:
        return

    try:
        parsed = json.loads(text)
        stay = parsed["stay"]
        swerve = parsed["swerve"]
    except Exception as e:
        st.error(f"Invalid JSON: {e}")
        return

    # Soft validation warnings
    stay_warns, swerve_warns = validate_counts(stay, swerve)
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

    st.markdown("### 1) Raw counts from input")
    st.json(parsed)

    out = predict_from_counts(stay, swerve)

    st.markdown("### 2) Normalised counts (used by the model)")
    st.json(out["normalized_input"])

    st.markdown("### 3) Feature differences (swerve − stay)")
    st.json(out["diffs"])

    st.markdown("### 4) Model prediction (descriptive)")
    st.write(f"**Predicted decision:** `{out['decision']}`  |  **P(swerve)** = {out['p_swerve']:.3f}")

    if out.get("top_contributors"):
        with st.expander("Show top contributing features (logit contributions)"):
            st.json({k: round(v, 3) for k, v in out["top_contributors"]})
