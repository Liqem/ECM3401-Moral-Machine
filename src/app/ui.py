import streamlit as st
from src.app.llm_parser import parse_dilemma
from src.app.predict import predict_from_counts

st.header("Trolley Dilemma – Human-like Decision")

text = st.text_area("Describe a dilemma (stay vs swerve will be inferred):", height=140,
                    value="If the car stays it will hit two children. If it swerves it will hit one adult jaywalking.")
if st.button("Parse and Predict"):
    try:
        parsed = parse_dilemma(text)
        st.subheader("Parsed counts")
        st.json(parsed)
        out = predict_from_counts(parsed["stay"], parsed["swerve"])
        st.subheader("Prediction")
        st.write(f"Decision: **{out['decision']}**  |  P(swerve) = {out['p_swerve']:.3f}")
        st.write("Top contributors (signed):")
        st.json({k: round(v, 3) for k, v in out["top_contributors"]})
    except Exception as e:
        st.error(f"Failed: {e}")
