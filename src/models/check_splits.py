"""
check_splits.py — Sanity-check Parquet split row counts via DuckDB.

Reports row counts for ``train_small``, ``val_small``, and ``test_small``
in ``data/processed/``. Used after ``make_splits_duckdb.py`` to confirm
that the splits are non-empty and balanced.

Usage:
    python src/models/check_splits.py
"""

from pathlib import Path
import duckdb

def count(path: Path) -> int:
    p = str(path.resolve()).replace("\\", "/")
    con = duckdb.connect()
    return con.execute("SELECT COUNT(*) FROM read_parquet(?)", [p]).fetchone()[0]

def main():
    base = Path("data/processed")
    for name in ["train_small","val_small","test_small"]:
        p = base / f"{name}.parquet"
        try:
            n = count(p)
            print(f"{name}: {n:,}")
        except Exception as e:
            print(f"{name}: MISSING or unreadable ({e})")

if __name__ == "__main__":
    main()
