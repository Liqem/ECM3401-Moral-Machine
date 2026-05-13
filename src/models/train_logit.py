"""
train_logit.py — Train and calibrate the logistic regression model.

Trains a LogisticRegression with 5-fold grid search over C in {0.1, 1, 10},
wraps it in CalibratedClassifierCV with isotonic calibration, evaluates on
an internal held-out split, and saves the calibrated model and feature
names to ``models/`` for downstream use by the prediction pipeline.

Usage:
    python src/models/train_logit.py [path/to/train.parquet]

If no path is given, defaults to ``data/processed/train.parquet``.
"""

import sys, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

IN_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/processed/train.parquet"
OUT_DIR = Path("models"); OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_parquet(IN_PATH)
    X = df.filter(like="diff_")
    y = df["y"].astype(int)

    # Small internal split just for quick evaluation
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=1)

    # Light grid; n_jobs=1 to avoid Windows memmap explosion
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, solver="lbfgs"),
        {"C":[0.1,1,10]},
        cv=5, scoring="neg_log_loss", n_jobs=1, refit=True
    )
    grid.fit(X_tr, y_tr)

    # Probability calibration, prefit base model
    cal = CalibratedClassifierCV(grid.best_estimator_, method="isotonic", cv=5)
    cal.fit(X_tr, y_tr)

    p = cal.predict_proba(X_te)[:,1]
    yhat = (p>=0.5).astype(int)
    print("DATA:", IN_PATH)
    print("acc", round(accuracy_score(y_te,yhat),3),
          "logloss", round(log_loss(y_te,p),4),
          "brier", round(brier_score_loss(y_te,p),4))

    joblib.dump(cal, OUT_DIR/"logit.joblib")
    np.save(OUT_DIR/"feature_names.npy", X.columns.values)
    print("Saved -> models/logit.joblib, models/feature_names.npy")

if __name__ == "__main__":
    main()

