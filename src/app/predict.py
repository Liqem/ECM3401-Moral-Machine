"""
predict.py — End-to-end inference for one dilemma.

Loads the trained ``CalibratedClassifierCV`` model once at import time
and exposes a single public function, ``predict_from_counts``, which
handles normalisation, featurisation, prediction, and per-feature
contribution scoring in one call.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from src.app.normalize import normalize_counts
from src.app.featurize import featurize_input


def _repo_root() -> Path:
    # src/app/predict.py is two directories below the repo root.
    return Path(__file__).resolve().parents[2]


MODEL = joblib.load(_repo_root() / "models" / "logit.joblib")


def _get_base_estimator(m) -> Any:
    """
    Unwrap a ``CalibratedClassifierCV`` to reach the underlying
    ``LogisticRegression`` so that ``coef_`` is accessible.

    scikit-learn's calibrated wrapper hides the estimator one level
    deeper than a plain model, so a consistent accessor is needed.
    """
    if hasattr(m, "calibrated_classifiers_") and m.calibrated_classifiers_:
        return m.calibrated_classifiers_[0].estimator
    if hasattr(m, "base_estimator_"):
        return m.base_estimator_
    return m


def predict_from_counts(
    stay: Dict[str, int],
    swerve: Dict[str, int],
) -> Dict[str, Any]:
    """
    Run the full inference pipeline for a single dilemma.

    Steps:
        1. Normalise both option dicts to enforce logical consistency.
        2. Featurise into the 12-dimensional difference vector.
        3. Predict P(swerve) using the calibrated logistic model.
        4. Score per-feature contributions as ``coef_i × diff_i``.

    Parameters
    ----------
    stay:
        Raw count dict for the stay option (pre-normalisation).
    swerve:
        Raw count dict for the swerve option (pre-normalisation).

    Returns
    -------
    dict with keys:
        - ``decision``         : ``"swerve"`` or ``"stay"``
        - ``p_swerve``         : calibrated probability in [0, 1]
        - ``normalized_input`` : ``{"stay": ..., "swerve": ...}`` after normalisation
        - ``diffs``            : feature difference dict
        - ``top_contributors`` : list of ``(feature_name, contribution)`` tuples,
                                 sorted by absolute contribution, top 8
    """
    stay_n, swerve_n = normalize_counts(stay, swerve)
    diffs = featurize_input(stay_n, swerve_n)

    # Respect the feature order the model was trained on to prevent
    # silent column misalignment.
    cols: List[str] = (
        list(MODEL.feature_names_in_)
        if hasattr(MODEL, "feature_names_in_")
        else sorted(diffs.keys())
    )

    X = pd.DataFrame([[diffs.get(c, 0) for c in cols]], columns=cols)
    p_swerve = float(MODEL.predict_proba(X)[0][1])
    decision = "swerve" if p_swerve >= 0.5 else "stay"

    # Per-feature contributions: coefficient × feature value.
    # Positive contribution → pushes toward swerve; negative → toward stay.
    top_contributors: List[Tuple[str, float]] = []
    base = _get_base_estimator(MODEL)
    if hasattr(base, "coef_") and base.coef_ is not None:
        coef = base.coef_[0]
        contributions = [
            (k, float(v) * float(c))
            for k, v, c in zip(diffs.keys(), diffs.values(), coef)
        ]
        contributions.sort(key=lambda t: abs(t[1]), reverse=True)
        top_contributors = contributions[:8]

    return {
        "decision":         decision,
        "p_swerve":         p_swerve,
        "normalized_input": {"stay": stay_n, "swerve": swerve_n},
        "diffs":            diffs,
        "top_contributors": top_contributors,
    }
