from pathlib import Path
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error (ECE)."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    bin_ids = np.digitize(y_prob, np.linspace(0, 1, n_bins + 1)) - 1
    accs = [y_true[bin_ids == i].mean() if np.any(bin_ids == i) else 0 for i in range(n_bins)]
    preds = [y_prob[bin_ids == i].mean() if np.any(bin_ids == i) else 0 for i in range(n_bins)]
    weights = [np.mean(bin_ids == i) for i in range(n_bins)]
    ece = np.sum(np.abs(np.array(accs) - np.array(preds)) * np.array(weights))
    return ece, prob_true, prob_pred

def main():
    model = joblib.load("models/logit.joblib")
    feats = np.load("models/feature_names.npy", allow_pickle=True)
    df = pd.read_parquet("data/processed/test_small.parquet")

    X = df[list(feats)]
    y = df["y"].astype(int)
    p = model.predict_proba(X)[:,1]

    brier = brier_score_loss(y, p)
    ece, prob_true, prob_pred = expected_calibration_error(y, p)

    plt.figure(figsize=(5,5))
    plt.plot(prob_pred, prob_true, "o-", label="Model")
    plt.plot([0,1], [0,1], "--", color="gray", label="Perfect calibration")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title(f"Calibration curve (Brier={brier:.3f}, ECE={ece:.3f})")
    plt.legend()

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports/calibration.png")
    plt.savefig(out, dpi=200)
    plt.show()
    print(f"Saved {out}")
    print(f"Brier score: {brier:.4f}, ECE: {ece:.4f}")

if __name__ == "__main__":
    main()
