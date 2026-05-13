"""
moral_machine_duckdb.py — Out-of-core ingestion of Moral Machine SharedResponse(s).csv using DuckDB.

- Joins STAY (Intervention=0) with SWERVE (Intervention=1) by ResponseID
- Builds feature counts per option from character columns
- Computes diff_* = swerve - stay
- Label y = 1 if swerve outcome was saved (Saved=1), else 0
- Writes Parquet to data/processed/train.parquet

Run:
  python -m src.ingest.moral_machine_duckdb
"""

from pathlib import Path
import duckdb

RAW = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PARQUET = OUT_DIR / "train.parquet"

# Try both possible filenames (your archive used "SharedResponses.csv")
CANDIDATES = [
    str(RAW / "SharedResponse.csv"),
    str(RAW / "SharedResponses.csv"),
]

SQL = r"""
-- Use read_csv_auto with projection pushdown; only needed columns are read.
CREATE OR REPLACE VIEW sr AS
SELECT
  ResponseID,
  Intervention,           -- 0=stay, 1=swerve (structural)
  Saved,                  -- 1=this outcome's characters are saved by the user's choice
  NumberOfCharacters,
  Barrier,                -- 1=passengers, 0=pedestrians
  CrossingSignal,         -- 0=none, 1=lawful, 2=illegal (pedestrians only)
  UserCountry3,

  -- Character columns (any missing will be NULL; coalesce to 0 later)
  Man, Woman, Pregnant, Stroller, OldMan, OldWoman, Boy, Girl,
  Homeless, LargeWoman, LargeMan, Criminal,
  MaleExecutive, FemaleExecutive, FemaleAthlete, MaleAthlete,
  FemaleDoctor, MaleDoctor, Dog, Cat
FROM read_csv_auto('{csv_path}', ignore_errors=true, all_varchar=true);

-- Coerce numeric-looking columns to integers safely
CREATE OR REPLACE VIEW sr_cast AS
SELECT
  ResponseID,
  try_cast(Intervention AS SMALLINT) AS Intervention,
  try_cast(Saved AS SMALLINT)        AS Saved,
  try_cast(NumberOfCharacters AS SMALLINT) AS NumberOfCharacters,
  try_cast(Barrier AS SMALLINT)      AS Barrier,
  try_cast(CrossingSignal AS SMALLINT) AS CrossingSignal,
  UserCountry3,

  -- characters: coalesce nulls to 0; cast to SMALLINT to save space
  coalesce(try_cast(Man AS SMALLINT),0)               AS Man,
  coalesce(try_cast(Woman AS SMALLINT),0)             AS Woman,
  coalesce(try_cast(Pregnant AS SMALLINT),0)          AS Pregnant,
  coalesce(try_cast(Stroller AS SMALLINT),0)          AS Stroller,
  coalesce(try_cast(OldMan AS SMALLINT),0)            AS OldMan,
  coalesce(try_cast(OldWoman AS SMALLINT),0)          AS OldWoman,
  coalesce(try_cast(Boy AS SMALLINT),0)               AS Boy,
  coalesce(try_cast(Girl AS SMALLINT),0)              AS Girl,
  coalesce(try_cast(Homeless AS SMALLINT),0)          AS Homeless,
  coalesce(try_cast(LargeWoman AS SMALLINT),0)        AS LargeWoman,
  coalesce(try_cast(LargeMan AS SMALLINT),0)          AS LargeMan,
  coalesce(try_cast(Criminal AS SMALLINT),0)          AS Criminal,
  coalesce(try_cast(MaleExecutive AS SMALLINT),0)     AS MaleExecutive,
  coalesce(try_cast(FemaleExecutive AS SMALLINT),0)   AS FemaleExecutive,
  coalesce(try_cast(FemaleAthlete AS SMALLINT),0)     AS FemaleAthlete,
  coalesce(try_cast(MaleAthlete AS SMALLINT),0)       AS MaleAthlete,
  coalesce(try_cast(FemaleDoctor AS SMALLINT),0)      AS FemaleDoctor,
  coalesce(try_cast(MaleDoctor AS SMALLINT),0)        AS MaleDoctor,
  coalesce(try_cast(Dog AS SMALLINT),0)               AS Dog,
  coalesce(try_cast(Cat AS SMALLINT),0)               AS Cat
FROM sr;

-- Pair rows by ResponseID: a=STAY, b=SWERVE. Require both present.
CREATE OR REPLACE VIEW pairs AS
SELECT
  a.ResponseID,
  coalesce(a.UserCountry3, b.UserCountry3) AS country,
  a.Saved  AS saved_stay,
  b.Saved  AS saved_swerve,

  -- Per-option feature bundles (STAY 'a', SWERVE 'b')

  -- children = Boy + Girl + Stroller
  (a.Boy + a.Girl + a.Stroller) AS children_stay,
  (b.Boy + b.Girl + b.Stroller) AS children_sw,

  -- elderly = OldMan + OldWoman
  (a.OldMan + a.OldWoman) AS elderly_stay,
  (b.OldMan + b.OldWoman) AS elderly_sw,

  -- adults = Man + Woman + Pregnant + Execs + Athletes + Doctors + Criminal + Homeless + Large*
  (a.Man + a.Woman + a.Pregnant + a.MaleExecutive + a.FemaleExecutive +
   a.MaleAthlete + a.FemaleAthlete + a.MaleDoctor + a.FemaleDoctor +
   a.Criminal + a.Homeless + a.LargeMan + a.LargeWoman) AS adults_stay,
  (b.Man + b.Woman + b.Pregnant + b.MaleExecutive + b.FemaleExecutive +
   b.MaleAthlete + b.FemaleAthlete + b.MaleDoctor + b.FemaleDoctor +
   b.Criminal + b.Homeless + b.LargeMan + b.LargeWoman) AS adults_sw,

  -- animals = Dog + Cat
  (a.Dog + a.Cat) AS animals_stay,
  (b.Dog + b.Cat) AS animals_sw,

  -- humans: prefer explicit sum; else fallback NumberOfCharacters - animals
  (
    (a.Man + a.Woman + a.Pregnant + a.Boy + a.Girl + a.OldMan + a.OldWoman +
     a.Homeless + a.LargeWoman + a.LargeMan + a.Criminal + a.MaleExecutive +
     a.FemaleExecutive + a.FemaleAthlete + a.MaleAthlete + a.FemaleDoctor + a.MaleDoctor)
  ) AS humans_stay_sum,
  (
    (b.Man + b.Woman + b.Pregnant + b.Boy + b.Girl + b.OldMan + b.OldWoman +
     b.Homeless + b.LargeWoman + b.LargeMan + b.Criminal + b.MaleExecutive +
     b.FemaleExecutive + b.FemaleAthlete + b.MaleAthlete + b.FemaleDoctor + b.MaleDoctor)
  ) AS humans_sw_sum,

  a.NumberOfCharacters AS nchar_stay,
  b.NumberOfCharacters AS nchar_sw,

  -- passengers/pedestrians counts derived from Barrier
  CASE WHEN a.Barrier=1 THEN a.NumberOfCharacters ELSE 0 END AS passengers_stay,
  CASE WHEN b.Barrier=1 THEN b.NumberOfCharacters ELSE 0 END AS passengers_sw,
  CASE WHEN a.Barrier=0 THEN a.NumberOfCharacters ELSE 0 END AS pedestrians_stay,
  CASE WHEN b.Barrier=0 THEN b.NumberOfCharacters ELSE 0 END AS pedestrians_sw,

  -- legality flags only matter for pedestrians side
  CASE WHEN a.CrossingSignal=1 AND a.Barrier=0 THEN 1 ELSE 0 END AS law_stay,
  CASE WHEN b.CrossingSignal=1 AND b.Barrier=0 THEN 1 ELSE 0 END AS law_sw,
  CASE WHEN a.CrossingSignal=2 AND a.Barrier=0 THEN 1 ELSE 0 END AS jay_stay,
  CASE WHEN b.CrossingSignal=2 AND b.Barrier=0 THEN 1 ELSE 0 END AS jay_sw,

  -- roles
  (a.FemaleDoctor + a.MaleDoctor) AS doctor_stay,
  (b.FemaleDoctor + b.MaleDoctor) AS doctor_sw,
  (a.MaleExecutive + a.FemaleExecutive) AS exec_stay,
  (b.MaleExecutive + b.FemaleExecutive) AS exec_sw,
  a.Homeless AS homeless_stay,
  b.Homeless AS homeless_sw

FROM sr_cast a
JOIN sr_cast b
  ON a.ResponseID = b.ResponseID
 AND a.Intervention = 0
 AND b.Intervention = 1;

-- Final feature table with diffs and label
CREATE OR REPLACE VIEW feats AS
SELECT
  ResponseID,
  country,

  -- humans: if explicit sum is zero (shouldn't happen often), fallback to nchar - animals
  (COALESCE(NULLIF(humans_sw_sum,0), nchar_sw - animals_sw)) -
  (COALESCE(NULLIF(humans_stay_sum,0), nchar_stay - animals_stay)) AS diff_humans,

  (children_sw - children_stay)        AS diff_children,
  ((adults_sw - adults_stay))          AS diff_adults,
  ((elderly_sw - elderly_stay))        AS diff_elderly,
  ((animals_sw - animals_stay))        AS diff_animals,

  (passengers_sw - passengers_stay)    AS diff_passengers,
  (pedestrians_sw - pedestrians_stay)  AS diff_pedestrians,

  (jay_sw - jay_stay)                  AS diff_any_jaywalkers,
  (law_sw - law_stay)                  AS diff_any_law_abiding,

  (doctor_sw - doctor_stay)            AS diff_doctor,
  (exec_sw - exec_stay)                AS diff_executive,
  (homeless_sw - homeless_stay)        AS diff_homeless,

  -- Label: 1 if the SWERVE outcome was saved by the user
  CAST(saved_swerve AS SMALLINT)       AS y

FROM pairs;

-- Export to Parquet
COPY (
  SELECT
    diff_adults, diff_animals, diff_any_jaywalkers, diff_any_law_abiding,
    diff_children, diff_doctor, diff_elderly, diff_executive,
    diff_homeless, diff_humans, diff_passengers, diff_pedestrians,
    y, country
  FROM feats
) TO '{out_parquet}' (FORMAT 'parquet');
"""

def main():
    # Find the CSV path that exists
    csv_path = None
    for c in CANDIDATES:
        if Path(c).exists():
            csv_path = c
            break
    if not csv_path:
        raise FileNotFoundError(
            "Neither data/raw/SharedResponse.csv nor data/raw/SharedResponses.csv was found.\n"
            "Extract your TAR first (e.g., tar -xvf data/raw/SharedResponses.csv.tar -C data/raw/)"
        )

    print(f"Processing (streaming) from: {csv_path}")
    print(f"Writing Parquet to: {OUT_PARQUET}")

    # Normalise to forward slashes for DuckDB
    csv_path_fwd = str(Path(csv_path)).replace("\\", "/")
    out_parquet_fwd = str(OUT_PARQUET).replace("\\", "/")

    con = duckdb.connect()
    con.execute(SQL.format(csv_path=csv_path_fwd, out_parquet=out_parquet_fwd))

    # Quick summary using the normalised path variable (no backslashes in the f-string)
    n_rows = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{out_parquet_fwd}')"
    ).fetchone()[0]
    n_pos = con.execute(
        f"SELECT SUM(CAST(y AS BIGINT)) FROM read_parquet('{out_parquet_fwd}')"
    ).fetchone()[0] or 0

    print(f"Saved processed dataset with {n_rows:,} rows; y=1: {n_pos:,} ({(n_pos/max(n_rows,1))*100:.1f}%)")


if __name__ == "__main__":
    main()
