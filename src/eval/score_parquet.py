from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

def main(path="data/processed/test_small.parquet"):
    feats = np.load("models/feature_names.npy", allow_pickle=True)
    model = joblib.load("models/logit.joblib")

    df = pd.read_parquet(path)
    X = df[list(feats)]
    y = df["y"].astype(int).to_numpy()

    p = model.predict_proba(X)[:,1]
    yhat = (p>=0.5).astype(int)

    print("DATA:", path)
    print("acc", round(accuracy_score(y,yhat),3),
          "logloss", round(log_loss(y,p),4),
          "brier", round(brier_score_loss(y,p),4))

if __name__ == "__main__":
    main()
