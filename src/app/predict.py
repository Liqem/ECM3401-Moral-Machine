from pathlib import Path
import joblib, numpy as np
from .normalize import normalize_counts
import pandas as pd
from .featurize_input import to_diff_features, to_model_row

# Load artifacts once
FEATURE_ORDER = np.load("models/feature_names.npy", allow_pickle=True)
MODEL = joblib.load("models/logit.joblib")

def predict_from_counts(stay: dict, swerve: dict):
    stay, swerve = normalize_counts(stay, swerve) 
    diffs = to_diff_features(stay, swerve)
    X = pd.DataFrame([diffs], columns=FEATURE_ORDER)
    p_swerve = MODEL.predict_proba(X)[0,1]
    decision = "swerve" if p_swerve >= 0.5 else "stay"
    # Quick contribution scores (coef * feature diffs)
    base = getattr(getattr(MODEL, "base_estimator_", MODEL), "coef_", None)
    if base is None and hasattr(MODEL, "calibrated_classifiers_"):
        # Average fold coefs
        coefs = []
        for cc in MODEL.calibrated_classifiers_:
            est = getattr(cc, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(est.coef_[0])
        coef = np.mean(np.vstack(coefs), axis=0) if coefs else np.zeros(X.shape[1])
    else:
        coef = base[0] if base is not None else np.zeros(X.shape[1])
    contrib = {k: float(v) for k, v in zip(FEATURE_ORDER.tolist(), (coef * X.values.ravel()))}
    top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    return {
       "decision": decision,
       "p_swerve": p_swerve,
       "diffs": diffs,
       "top_contributors": top,
       "normalized_input": {"stay": stay, "swerve": swerve},   # helpful to display
    }