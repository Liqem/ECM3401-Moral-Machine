"""
plot_coefficients.py — Visualise logistic regression coefficients.

Extracts coefficients from the trained ``CalibratedClassifierCV`` model
(averaging across cross-validation folds), plots a horizontal bar chart
ranked by coefficient value, and saves it to
``reports/coefficients.png``.

Coefficient sign convention:
    Positive → feature pushes the prediction toward *swerve*.
    Negative → feature pushes the prediction toward *stay*.

Usage:
    python -m src.eval.plot_coefficients
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np


def _coef_from_estimator(est) -> np.ndarray | None:
    """Return a 1-D coefficient array from *est*, or ``None`` if unavailable."""
    if est is None:
        return None
    if hasattr(est, "coef_"):
        c = est.coef_
        return c[0] if c.ndim == 2 else c
    # scikit-learn Pipeline: try last step with coef_.
    if hasattr(est, "named_steps"):
        for step in reversed(list(est.named_steps.values())):
            if hasattr(step, "coef_"):
                c = step.coef_
                return c[0] if getattr(c, "ndim", 1) == 2 else c
    return None


def extract_coef(model) -> np.ndarray:
    """
    Return coefficients averaged across CV folds for a
    ``CalibratedClassifierCV``, or from the underlying estimator
    directly for a plain ``LogisticRegression``.

    Raises
    ------
    AttributeError
        If no ``coef_`` attribute can be found on any layer of *model*.
    """
    if hasattr(model, "calibrated_classifiers_"):
        coefs = []
        for cc in model.calibrated_classifiers_:
            for attr in ("estimator", "base_estimator", "classifier"):
                coef = _coef_from_estimator(getattr(cc, attr, None))
                if coef is not None:
                    coefs.append(np.asarray(coef, dtype=float))
                    break
        if coefs:
            return np.mean(np.vstack(coefs), axis=0)

    base = (
        getattr(model, "base_estimator_", None)
        or getattr(model, "estimator", None)
        or model
    )
    coef = _coef_from_estimator(base)
    if coef is not None:
        return np.asarray(coef, dtype=float)

    raise AttributeError("Could not find coef_ on any layer of the model.")


def main() -> None:
    feats = np.load("models/feature_names.npy", allow_pickle=True)
    model = joblib.load("models/logit.joblib")
    coef  = extract_coef(model)

    order = np.argsort(coef)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(feats)[order], coef[order])
    ax.set_xlabel("Coefficient (log-odds)")
    ax.set_title("Logistic Model Coefficients (averaged across CV folds)")
    fig.tight_layout()

    out = Path("reports/coefficients.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
