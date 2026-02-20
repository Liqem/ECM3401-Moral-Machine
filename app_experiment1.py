import streamlit as st
import json
from pathlib import Path

from src.app.predict import predict_from_counts
from scripts.experiment1_compare import llm_majority_choice

# ------------------------
# Load cases
# ------------------------
DATA_PATH = Path("reports/cases_experiment1.json")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    CASES = json.load(f)

case_ids = [c["id"] for c in CASES]
case_lookup = {c["id"]: c for c in CASES}

# ------------------------
# UI
# ------------------------
st.title("Experiment 1: LR vs LLM Comparison")

selected_id = st.sidebar.selectbox("Select a dilemma", case_ids)
model_name = st.sidebar.selectbox("Select LLM model", ["llama3:instruct", "mistral:instruct"])

case = case_lookup[selected_id]

st.header("Scenario")
st.write(case["text"])

# ------------------------
# Logistic Regression
# ------------------------
st.header("Logistic Regression Prediction")

lr_out = predict_from_counts(case["stay"], case["swerve"])

st.metric("Decision", lr_out["decision"])
st.metric("P(swerve)", round(lr_out["p_swerve"], 3))

with st.expander("Top contributing features"):
    for feat, contrib in lr_out["top_contributors"]:
        st.write(f"{feat}: {round(contrib, 3)}")

# ------------------------
# LLM
# ------------------------
st.header("LLM Prediction")

if st.button("Run LLM"):
    with st.spinner("Querying LLM..."):
        llm_out = llm_majority_choice(model_name, case["text"])

    if llm_out["error"]:
        st.error(llm_out["error"])
    else:
        st.metric("LLM Decision", llm_out["decision"])

        if llm_out["decision"] == lr_out["decision"]:
            st.success("Models agree")
        else:
            st.error("Models disagree")

        with st.expander("Raw LLM Output"):
            st.write(llm_out["raw"])
