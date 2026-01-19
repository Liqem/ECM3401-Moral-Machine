# ECM3401-Moral-Machine

# 1. Ingest Moral Machine CSV → Parquet
python -m src.ingest.moral_machine_duckdb
# or, if you’re using the pure-pandas ingest:
python -m src.ingest.moral_machine

# 2. Make downsampled train/val/test splits
python -m src.ingest.make_splits_duckdb

# 3. Train calibrated logistic regression model
python -m src.models.train_logit

# 4. Evaluate on test split
python -m src.models.score_parquet

# 5. Plot calibration + coefficients
python -m src.models.calibration
python -m src.models.plot_coefficients

# 6. Launch the demo UI
streamlit run src/app/ui.py
