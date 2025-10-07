import numpy as np, joblib
from pathlib import Path

FEATURE_ORDER = np.load("models/feature_names.npy", allow_pickle=True)
MODEL = joblib.load(Path("models")/"logit.joblib")

def score(diff_feats: dict) -> dict:
    x = np.array([diff_feats.get(k,0) for k in FEATURE_ORDER])
    p = MODEL.predict_proba([x])[0,1]
    base = getattr(MODEL, "base_estimator_", MODEL)
    beta = base.coef_[0]
    contrib = {k: float(beta[i]*x[i]) for i,k in enumerate(FEATURE_ORDER)}
    decision = "swerve" if p>=0.5 else "stay"
    return {
        "decision": decision,
        "probability": float(p),
        "top_contributors": sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    }
