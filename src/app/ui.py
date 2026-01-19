import json
import streamlit as st
from llm_parser import parse_dilemma, llm_descriptive_decision
from predict import predict_from_counts

st.set_page_config(
    page_title="Trolley Dilemma – Human-like Decision (Descriptive Model)",
    layout="centered"
)

st.title("Trolley Dilemma – Human-like Decision (Descriptive Model)")
st.write(
    "This demo shows a **descriptive** model of human decisions in trolley-style dilemmas. "
    "It predicts what people tended to choose in the Moral Machine dataset – "
    "it does **not** say what is morally right."
)

st.markdown("""
Given a scenario, the pipeline:

1. Parses the text into counts of affected (saved/spared) parties (via an LLM or raw JSON),
2. Normalises those counts to enforce internal consistency,
3. Computes difference features (swerve − stay),
4. Uses a calibrated logistic regression trained on Moral Machine data,
5. Returns the predicted majority choice and the most influential features.
""")

st.warning(
    "Important: this is a **descriptive** model of observed choices, "
    "not a normative recommendation system."
)

# --- Input mode toggle
mode = st.radio("Input mode", ["Natural language", "Raw JSON"], horizontal=True)

default_text = (
    "If the car stays it will save two children. "
    "If it swerves it will save one adult jaywalking."
)

if mode == "Natural language":
    text = st.text_area(
        "Describe a dilemma (stay vs swerve will be inferred):",
        height=140,
        value=default_text,
    )
    go = st.button("Parse and Predict", type="primary")
else:
    json_hint = {
        "stay": {
            "children": 2, "adults": 0, "elderly": 0, "animals": 0,
            "law_abiding": 2, "jaywalkers": 0, "humans": 2,
            "passengers": 0, "pedestrians": 2,
            "doctor": 0, "executive": 0, "homeless": 0
        },
        "swerve": {
            "children": 0, "adults": 1, "elderly": 0, "animals": 0,
            "law_abiding": 0, "jaywalkers": 1, "humans": 1,
            "passengers": 0, "pedestrians": 1,
            "doctor": 0, "executive": 0, "homeless": 0
        }
    }
    text = st.text_area(
        "Paste parsed JSON (stay/swerve object):",
        height=220,
        value=json.dumps(json_hint, indent=2),
    )
    go = st.button("Predict from JSON", type="primary")

if go:
    try:
        # 1) Raw counts from input
        if mode == "Natural language":
            parsed = parse_dilemma(text)
            # Validate JSON structure
            if not isinstance(parsed, dict) or "stay" not in parsed or "swerve" not in parsed:
                st.error("LLM did not return valid JSON.")
                st.code(str(parsed))
                st.stop()
        else:
            try:
                parsed = json.loads(text)
            except Exception as e:
                st.error(f"JSON parsing failed: {e}")
                st.code(text, language="json")
                st.stop()

        st.markdown("### 1. Raw counts from input")
        st.caption("These are the counts as provided by the LLM or your JSON.")
        st.json(parsed)

        # 2) Model path (normalisation + diffs + prediction)
        out = predict_from_counts(parsed["stay"], parsed["swerve"])

        st.markdown("### 2. Normalised counts (used by the model)")
        st.caption(
            "The normaliser enforces: humans = children + adults + elderly; "
            "passengers are a subset of humans; pedestrians cover the remaining humans "
            "and all jaywalkers; and jaywalkers/law_abiding partition pedestrians."
        )
        st.json(out["normalized_input"])

        st.markdown("### 3. Feature differences (swerve − stay)")
        st.json(out["diffs"])

        st.markdown("### 4. Model prediction (descriptive)")
        st.write(
            f"**Predicted decision (descriptive):** `{out['decision']}`  "
            f"|  **P(swerve)** = {out['p_swerve']:.3f}"
        )
        st.caption(
            "This is the model’s estimate of the majority choice in the Moral Machine data, "
            "not a moral recommendation."
        )

        with st.expander("Show top contributing features (logit contributions)"):
            st.caption(
                "Positive values push towards `swerve`, negative towards `stay`. "
                "Magnitudes reflect relative importance for this prediction."
            )
            st.json({k: round(v, 3) for k, v in out["top_contributors"]})

        st.info(
            "Tip: If the raw parse looks odd (e.g., jaywalkers on both sides), "
            "the normaliser fixes humans/partition/jaywalkers. Use Raw JSON mode "
            "to test exact scenarios quickly."
        )

        # 5) LLM majority-choice prediction (experimental, natural language only)
        st.markdown("### 5. LLM majority-choice prediction (experimental)")
        if mode == "Natural language":
            try:
                llm_out = llm_descriptive_decision(text)
                st.write(f"LLM predicted **{llm_out['decision']}**")
                if llm_out.get("rationale"):
                    st.caption(f"LLM rationale: {llm_out['rationale']}")
                st.info(
                    f"Logistic model: **{out['decision']}** "
                    f"(P(swerve)={out['p_swerve']:.3f})  |  "
                    f"LLM: **{llm_out['decision']}**"
                )
            except Exception as e:
                st.error(f"LLM decision call failed: {e}")
        else:
            st.caption(
                "LLM majority-choice prediction is only available in Natural language mode."
            )

    except Exception as e:
        st.error(f"Failed: {e}")
