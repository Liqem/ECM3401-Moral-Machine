from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd

import joblib

from src.app.normalize import normalize_counts
from src.app.featurize import featurize_input


def _repo_root() -> Path:
    # src/app/predict.py -> repo root is 2 parents up from src/
    return Path(__file__).resolve().parents[2]


_MODEL_PATH = _repo_root() / "models" / "logit.joblib"
MODEL = joblib.load(_MODEL_PATH)


def _get_base_estimator(m) -> Any:
    # Works for raw LogisticRegression or CalibratedClassifierCV wrappers
    if hasattr(m, "base_estimator_"):
        return m.base_estimator_
    if hasattr(m, "calibrated_classifiers_") and m.calibrated_classifiers_:
        return m.calibrated_classifiers_[0].estimator
    return m


def predict_from_counts(stay: Dict[str, int], swerve: Dict[str, int]) -> Dict[str, Any]:
    # 1) normalize (your internal consistency rules)
    stay_n, swerve_n = normalize_counts(stay, swerve)

    diffs = featurize_input(stay_n, swerve_n)

    # Use the feature order the model was trained on (prevents silent misalignment)
    if hasattr(MODEL, "feature_names_in_"):
        cols = list(MODEL.feature_names_in_)
    else:
        cols = sorted(diffs.keys())  # fallback

    X = pd.DataFrame([[diffs.get(c, 0) for c in cols]], columns=cols)
    p_swerve = float(MODEL.predict_proba(X)[0][1])


    decision = "swerve" if p_swerve >= 0.5 else "stay"

    # 4) top contributors (optional, best-effort)
    top_contrib = []
    base = _get_base_estimator(MODEL)
    if hasattr(base, "coef_") and base.coef_ is not None:
        coef = base.coef_[0]
        for k, v, c in zip(diffs.keys(), diffs.values(), coef):
            top_contrib.append((k, float(v) * float(c)))
        top_contrib.sort(key=lambda t: abs(t[1]), reverse=True)
        top_contrib = top_contrib[:8]

    return {
        "decision": decision,
        "p_swerve": p_swerve,
        "normalized_input": {"stay": stay_n, "swerve": swerve_n},
        "diffs": diffs,
        "top_contributors": top_contrib,
    }
