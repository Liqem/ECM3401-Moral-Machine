"""
Ingest Moral Machine 'SharedResponse.csv' into model-ready features.

Input (expected in data/raw/):
  - SharedResponse.csv   # sometimes extracted as SharedResponses.csv (plural)

Output:
  - data/processed/train.parquet
    Columns:
      diff_children, diff_adults, diff_elderly, diff_humans, diff_animals,
      diff_passengers, diff_pedestrians, diff_any_jaywalkers, diff_any_law_abiding,
      diff_doctor, diff_executive, diff_homeless,
      y  (1 if SWERVE was saved by the user; else 0)
      country (optional: from UserCountry3 when available)

Usage:
  python -m src.ingest.moral_machine
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Filenames to try (your archive might extract as either singular or plural)
CANDIDATE_FILES = [
    RAW_DIR / "SharedResponse.csv",
    RAW_DIR / "SharedResponses.csv",
]

# Character columns described in the README
CHAR_COLS = [
    "Man", "Woman", "Pregnant", "Stroller", "OldMan", "OldWoman",
    "Boy", "Girl", "Homeless", "LargeWoman", "LargeMan", "Criminal",
    "MaleExecutive", "FemaleExecutive", "FemaleAthlete", "MaleAthlete",
    "FemaleDoctor", "MaleDoctor", "Dog", "Cat",
]

# Structural columns we rely on
NEEDED_COLS = [
    "ResponseID", "Intervention", "Saved", "NumberOfCharacters",
    "Barrier", "CrossingSignal", "UserCountry3"
]

# === helpers ===

def _find_shared_response_path() -> Path:
    for p in CANDIDATE_FILES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find SharedResponse.csv (or SharedResponses.csv) in data/raw/.\n"
        "Extract your tar archive so one of these exists:\n"
        "  data/raw/SharedResponse.csv  OR  data/raw/SharedResponses.csv"
    )

def _make_case_insensitive_map(cols: List[str]) -> Dict[str, str]:
    """Return a mapping from lowercased col name -> actual col name."""
    return {c.lower(): c for c in cols}

def _require_columns(df: pd.DataFrame, needed: List[str]) -> Dict[str, str]:
    """
    Ensure required columns (case-insensitive) exist. Returns a dict mapping the canonical
    name -> actual df column name. Raises if something is missing.
    """
    cmap = _make_case_insensitive_map(df.columns.tolist())
    resolved = {}
    missing = []
    for key in needed:
        k = key.lower()
        if k in cmap:
            resolved[key] = cmap[k]
        else:
            missing.append(key)
    if missing:
        raise KeyError(f"Missing required columns in SharedResponse CSV: {missing}")
    return resolved

def _get_char_cols_present(df: pd.DataFrame) -> Dict[str, str]:
    """Return mapping of character column canonical name -> actual df column name (case-insensitive), skip missing."""
    cmap = _make_case_insensitive_map(df.columns.tolist())
    out = {}
    for c in CHAR_COLS:
        if c.lower() in cmap:
            out[c] = cmap[c.lower()]
    return out

def _coerce_int_series(s: pd.Series) -> pd.Series:
    # Some columns are float-like (0.0); coerce to int safely
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)

def _build_option_features(row: pd.Series, char_map: Dict[str, str]) -> Dict[str, int]:
    """
    Build features for ONE outcome (row) according to our schema:
      children = Boy + Girl + Stroller
      adults   = Man + Woman + Pregnant + Executives + Athletes + Doctors + Criminal + Homeless + LargeMan + LargeWoman
      elderly  = OldMan + OldWoman
      animals  = Dog + Cat
      humans   = NumberOfCharacters - animals   (fallback if some chars missing)
      passengers = NumberOfCharacters if Barrier == 1 else 0
      pedestrians = NumberOfCharacters if Barrier == 0 else 0
      any_law_abiding = 1 if CrossingSignal == 1 else 0  (applies when pedestrians)
      any_jaywalkers  = 1 if CrossingSignal == 2 else 0  (applies when pedestrians)
      doctor   = FemaleDoctor + MaleDoctor
      executive= MaleExecutive + FemaleExecutive
      homeless = Homeless
    Returns integer counts/flags per option.
    """
    # Helper to read a character count safely
    def c(name: str) -> int:
        if name in char_map:
            return int(pd.to_numeric(row[char_map[name]], errors="coerce") or 0)
        return 0

    number = int(pd.to_numeric(row["__NumberOfCharacters__"], errors="coerce") or 0)
    barrier = int(pd.to_numeric(row["__Barrier__"], errors="coerce") or 0)  # 1 passengers, 0 pedestrians
    crossing = int(pd.to_numeric(row["__CrossingSignal__"], errors="coerce") or 0)  # 0 none, 1 lawful, 2 illegal

    # Character groups
    children = c("Boy") + c("Girl") + c("Stroller")
    elderly  = c("OldMan") + c("OldWoman")
    # Adults: include Pregnant, Man, Woman, Execs, Athletes, Doctors, Criminal, Homeless, Large variants
    adults = (
        c("Man") + c("Woman") + c("Pregnant") + c("MaleExecutive") + c("FemaleExecutive")
        + c("MaleAthlete") + c("FemaleAthlete") + c("MaleDoctor") + c("FemaleDoctor")
        + c("Criminal") + c("Homeless") + c("LargeMan") + c("LargeWoman")
    )
    animals = c("Dog") + c("Cat")
    # Humans: prefer explicit sum if possible; else fallback to number-animals
    human_sum = (
        c("Man") + c("Woman") + c("Pregnant") + c("Boy") + c("Girl")
        + c("OldMan") + c("OldWoman") + c("Homeless") + c("LargeWoman") + c("LargeMan")
        + c("Criminal") + c("MaleExecutive") + c("FemaleExecutive")
        + c("FemaleAthlete") + c("MaleAthlete")
        + c("FemaleDoctor") + c("MaleDoctor")
    )
    humans = human_sum if human_sum > 0 else max(0, number - animals)

    passengers = number if barrier == 1 else 0
    pedestrians = number if barrier == 0 else 0
    any_law = 1 if crossing == 1 and pedestrians > 0 else 0
    any_jay = 1 if crossing == 2 and pedestrians > 0 else 0
    doctor = c("FemaleDoctor") + c("MaleDoctor")
    executive = c("MaleExecutive") + c("FemaleExecutive")
    homeless = c("Homeless")

    return {
        "children": int(children),
        "adults": int(adults),
        "elderly": int(elderly),
        "humans": int(humans),
        "animals": int(animals),
        "passengers": int(passengers),
        "pedestrians": int(pedestrians),
        "any_law_abiding": int(any_law),
        "any_jaywalkers": int(any_jay),
        "doctor": int(doctor),
        "executive": int(executive),
        "homeless": int(homeless),
    }

def _pair_by_response(df: pd.DataFrame, colmap: Dict[str, str]) -> pd.DataFrame:
    """
    Turn outcome-level rows into scenario-level pairs:
      - Keep only ResponseIDs that have BOTH Interventions {0,1}
      - Build per-option features for STAY and SWERVE
      - Compute diff_* = swerve - stay
      - Label y = 1 if the SWERVE outcome has Saved == 1 else 0
    """
    # Basic types/coercions
    df = df.copy()

    # rename via map
    for canon, actual in colmap.items():
        if canon != actual:
            df[canon] = df[actual]

    # Cast important columns
    df["Intervention"] = _coerce_int_series(df["Intervention"])
    df["Saved"] = _coerce_int_series(df["Saved"])
    df["NumberOfCharacters"] = _coerce_int_series(df["NumberOfCharacters"])
    df["Barrier"] = _coerce_int_series(df["Barrier"])
    df["CrossingSignal"] = _coerce_int_series(df["CrossingSignal"])

    # Character columns map (only those present)
    char_map = _get_char_cols_present(df)

    # Keep only ResponseIDs with exactly two rows and containing {0,1} interventions
    grp = df.groupby("ResponseID", sort=False)

    records = []
    dropped_unpaired = 0
    dropped_badint = 0

    for resp_id, g in grp:
        if len(g) != 2:
            dropped_unpaired += 1
            continue
        inters = set(g["Intervention"].tolist())
        if inters != {0, 1}:
            dropped_badint += 1
            continue

        # Split rows
        row_stay = g[g["Intervention"] == 0].iloc[0].copy()
        row_swerve = g[g["Intervention"] == 1].iloc[0].copy()

        # Attach helper aliases used by feature builder
        for r in (row_stay, row_swerve):
            r["__NumberOfCharacters__"] = r["NumberOfCharacters"]
            r["__Barrier__"] = r["Barrier"]
            r["__CrossingSignal__"] = r["CrossingSignal"]

        feats_stay = _build_option_features(row_stay, char_map)
        feats_swerve = _build_option_features(row_swerve, char_map)

        # diff = swerve - stay
        diff = {f"diff_{k}": int(feats_swerve[k] - feats_stay[k]) for k in feats_stay.keys()}

        # Label: y = 1 if the SWERVE outcome was saved by the user else 0
        y = int(row_swerve["Saved"])

        # Country (same for both rows; if missing, set None)
        country = row_swerve.get("UserCountry3", None)

        rec = {**diff, "y": y, "country": country}
        records.append(rec)

    if dropped_unpaired or dropped_badint:
        print(f"Skipped {dropped_unpaired} unpaired scenarios and {dropped_badint} scenarios lacking both interventions.")

    return pd.DataFrame.from_records(records)

def load_and_process() -> pd.DataFrame:
    path = _find_shared_response_path()
    print(f"Loading raw data: {path}")

    df = pd.read_csv(path)
    colmap = _require_columns(df, NEEDED_COLS)
    out = _pair_by_response(df, colmap)

    # Stable column order (features first, then y, then country)
    feature_cols = [c for c in out.columns if c.startswith("diff_")]
    feature_cols.sort()
    cols = feature_cols + ["y", "country"]
    out = out[cols]

    # Basic sanity
    if out.empty:
        raise RuntimeError("After processing, no paired scenarios remained. Check raw file and filters.")
    return out

def save_processed(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved processed dataset: {out_path}")
    # Quick summary
    n = len(df)
    pos = int(df["y"].sum())
    neg = n - pos
    print(f"Rows: {n} | y=1: {pos} ({pos/n:.1%}) | y=0: {neg} ({neg/n:.1%})")

def main():
    try:
        df = load_and_process()
        save_processed(df, OUT_DIR / "train.parquet")
    except FileNotFoundError as e:
        print(str(e))
        print("\nTIP: Extract your TARs so SharedResponse.csv exists under data/raw/.")
        print("Example (PowerShell):  tar -xvf data/raw/SharedResponses.csv.tar -C data/raw/\n")
    except KeyError as e:
        print("Column mismatch error:", e)
        print("Open the CSV and verify column names match the README. Adjust CHAR_COLS/NEEDED_COLS if needed.")
    except Exception as e:
        print("Unexpected error:", repr(e))
        raise

if __name__ == "__main__":
    main()
