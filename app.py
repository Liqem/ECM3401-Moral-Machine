"""
app.py — Streamlit application entry point.

Renders a three-tab interface:
  Tab 1 – Dilemma Predictor: interactive LR model demonstration.
  Tab 2 – Experiment 1 Dashboard: LR vs LLM comparison results.
  Tab 3 – Experiment 2: between-subjects behavioural study participant flow.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src.app.ui import (
    render_predictor_tab,
    render_experiment1_tab,
    render_experiment2_tab,
)

st.set_page_config(page_title="Trolley Dilemma – Descriptive Model", layout="wide")

st.title("Trolley Dilemma – Human-like Decision (Descriptive Model)")
st.write(
    "This is a descriptive model: it predicts what people tended to choose "
    "in the Moral Machine dataset — not what is morally right."
)

tab1, tab2, tab3 = st.tabs(
    ["Dilemma predictor", "Experiment 1 dashboard", "Experiment 2 builder"]
)

with tab1:
    render_predictor_tab()

with tab2:
    render_experiment1_tab()

with tab3:
    render_experiment2_tab()
