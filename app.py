"""
app.py — Streamlit application entry point.

Renders a three-tab interface:
  Tab 1 - Dilemma Predictor: interactive LR model demonstration.
  Tab 2 - Experiment 1 Dashboard: LR vs LLM comparison results.
  Tab 3 - Experiment 2: between-subjects behavioural study participant flow.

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

st.set_page_config(page_title="Trolley Dilemma - Descriptive Model", layout="wide")

st.title("Moral Decision Study")
st.write(
    "Welcome. Please select the Experiment 2 tab above to begin the study."
)

# Experiment 2 is the default landing tab for participant sessions.
tab3, tab1, tab2 = st.tabs(
    ["Experiment 2: Participant Study", "Dilemma predictor", "Experiment 1 dashboard"]
)

with tab3:
    render_experiment2_tab()

with tab1:
    render_predictor_tab()

with tab2:
    render_experiment1_tab()