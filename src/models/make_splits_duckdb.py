"""
make_splits_duckdb.py — Build downsampled train/val/test splits via DuckDB.

Reads ``data/processed/train.parquet`` (the full ingested Moral Machine
dataset), assigns each row a uniform random split key, and writes three
downsampled Parquet files to the same directory:

    train_small.parquet  ~0.8% of all rows  (split key < 0.80)
    val_small.parquet    ~0.1% of all rows  (0.80 <= split key < 0.90)
    test_small.parquet   ~0.1% of all rows  (split key >= 0.90)

The downsampling is deliberate: full-size splits are not needed for the
modelling and evaluation stages, and the smaller files keep loading times
short on local hardware.

Usage:
    python src/models/make_splits_duckdb.py
"""

from pathlib import Path
import duckdb

PARQ = Path("data/processed/train.parquet")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

def main():
    con = duckdb.connect()
    # forward-slash paths for DuckDB
    p = str(PARQ.resolve()).replace("\\", "/")
    train_small = str((OUT / "train_small.parquet").resolve()).replace("\\", "/")
    val_small   = str((OUT / "val_small.parquet").resolve()).replace("\\", "/")
    test_small  = str((OUT / "test_small.parquet").resolve()).replace("\\", "/")

    # Base view with a uniform split key
    con.execute(f"CREATE OR REPLACE VIEW d AS SELECT *, random() AS r FROM read_parquet('{p}')")

    # Downsample by adding a 2nd random() condition. Tune the rates if you want smaller/larger files.
    # ~0.8% of ALL rows -> train_small (since r<0.80 AND random()<0.01)
    con.execute(f"""
      COPY (
        SELECT * FROM d
        WHERE r < 0.80
          AND random() < 0.01
      ) TO '{train_small}' (FORMAT 'parquet');
    """)

    # ~1% of the 10% val slice -> ~0.1% of ALL rows
    con.execute(f"""
      COPY (
        SELECT * FROM d
        WHERE r >= 0.80 AND r < 0.90
          AND random() < 0.10
      ) TO '{val_small}' (FORMAT 'parquet');
    """)

    # ~1% of the 10% test slice -> ~0.1% of ALL rows
    con.execute(f"""
      COPY (
        SELECT * FROM d
        WHERE r >= 0.90
          AND random() < 0.10
      ) TO '{test_small}' (FORMAT 'parquet');
    """)

    # Quick counts
    for name, path in [("train_small", train_small),
                       ("val_small", val_small),
                       ("test_small", test_small)]:
        cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{path}')").fetchone()[0]
        print(f"{name}: {cnt:,}")

if __name__ == "__main__":
    main()
