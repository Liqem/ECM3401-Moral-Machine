import streamlit as st, json
from src.features.validate import validate_features
from src.features.schema import diff_features
from src.models.infer import score

st.title("Human-like Trolley Decision (Descriptive Model)")

st.write("Paste a JSON with the schema `option_stay` and `option_swerve` "
         "(integers only). Example:")
st.code('''{
  "option_stay":   {"children":0,"adults":2,"elderly":0,"humans":2,"animals":0,
                    "passengers":0,"pedestrians":2,"any_jaywalkers":0,"any_law_abiding":1,
                    "doctor":0,"executive":0,"homeless":0},
  "option_swerve": {"children":1,"adults":0,"elderly":0,"humans":1,"animals":0,
                    "passengers":1,"pedestrians":0,"any_jaywalkers":0,"any_law_abiding":1,
                    "doctor":1,"executive":0,"homeless":0}
}''', language="json")

txt = st.text_area("Your JSON", height=220, value="")
fairness = st.checkbox("Fairness mode (remove status/occupation)", value=False)

if st.button("Decide"):
    try:
        obj = json.loads(txt)
        ok, err = validate_features(obj)
        if not ok:
            st.error(f"Invalid JSON: {err}")
        else:
            if fairness:
                for side in ["option_stay","option_swerve"]:
                    for k in ["doctor","executive","homeless"]:
                        obj[side][k] = 0
            x = diff_features(obj["option_stay"], obj["option_swerve"])
            out = score(x)
            st.subheader(f"Decision: {out['decision']}")
            st.write(f"Probability (swerve): {out['probability']:.3f}")
            st.write("Top contributors:")
            for k,v in out["top_contributors"]:
                st.write(f"- {k}: {v:+.3f}")
    except Exception as e:
        st.error(f"Error: {e}")
