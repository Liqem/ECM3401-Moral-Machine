import pandas as pd, numpy as np, joblib, os
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

DATA = Path("data/processed/train.parquet")
OUT_DIR = Path("models"); OUT_DIR.mkdir(exist_ok=True, parents=True)

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing {DATA}. Create it in Phase 1 (ingest).")
    df = pd.read_parquet(DATA)

    X = df.filter(like="diff_").to_numpy()
    y = df["y"].astype(int).to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=1
    )

    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, solver="lbfgs"),
        {"C":[0.01,0.1,1,10]},
        cv=5, scoring="neg_log_loss", n_jobs=-1
    )
    grid.fit(X_tr, y_tr)

    cal = CalibratedClassifierCV(grid.best_estimator_, method="isotonic", cv=5)
    cal.fit(X_tr, y_tr)

    p = cal.predict_proba(X_te)[:,1]
    yhat = (p>=0.5).astype(int)
    print("accuracy", round(accuracy_score(y_te,yhat),3))
    print("logloss", round(log_loss(y_te,p),4))
    print("brier", round(brier_score_loss(y_te,p),4))

    joblib.dump(cal, OUT_DIR/"logit.joblib")
    np.save(OUT_DIR/"feature_names.npy", df.filter(like="diff_").columns.values)

if __name__ == "__main__":
    main()
