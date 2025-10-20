from pathlib import Path
import joblib, numpy as np, matplotlib.pyplot as plt

def _extract_coef_from_estimator(est):
    """Return 1D coef array from an estimator or pipeline, or None."""
    if est is None:
        return None
    # Plain estimator with coef_
    if hasattr(est, "coef_"):
        c = est.coef_
        return c[0] if c.ndim == 2 else c
    # scikit-learn Pipeline
    if hasattr(est, "named_steps"):
        # try last step with coef_
        for step_name in reversed(list(est.named_steps.keys())):
            step = est.named_steps[step_name]
            if hasattr(step, "coef_"):
                c = step.coef_
                return c[0] if getattr(c, "ndim", 1) == 2 else c
    return None

def extract_coef(model):
    """
    Returns averaged coefficients across CV folds for CalibratedClassifierCV.
    Works across sklearn variants: looks for .estimator, .base_estimator, or .classifier.
    Falls back to model.base_estimator_ if present.
    """
    # Case 1: CalibratedClassifierCV with per-fold calibrated classifiers
    if hasattr(model, "calibrated_classifiers_"):
        coefs = []
        for cc in model.calibrated_classifiers_:
            for attr in ("estimator", "base_estimator", "classifier"):
                est = getattr(cc, attr, None)
                coef = _extract_coef_from_estimator(est)
                if coef is not None:
                    coefs.append(np.asarray(coef, dtype=float))
                    break
        if coefs:
            return np.mean(np.vstack(coefs), axis=0)

    # Case 2: Prefit calibration or plain estimator
    base = getattr(model, "base_estimator_", None) or getattr(model, "estimator", None) or model
    coef = _extract_coef_from_estimator(base)
    if coef is not None:
        return np.asarray(coef, dtype=float)

    raise AttributeError("Could not find coef_ on any underlying estimator.")

def main():
    feats = np.load("models/feature_names.npy", allow_pickle=True)
    model = joblib.load("models/logit.joblib")
    coef = extract_coef(model)

    order = np.argsort(coef)
    plt.figure(figsize=(8,5))
    plt.barh(np.array(feats)[order], coef[order])
    plt.xlabel("Coefficient (log-odds)")
    plt.title("Logistic Model Coefficients (averaged across CV folds)")
    plt.tight_layout()

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports/coefficients.png")
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")

    # Show for local debugging (optional)
    # plt.show()

if __name__ == "__main__":
    main()
