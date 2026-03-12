"""
smoke_ui_cases.py — Smoke test for the full predict_from_counts pipeline.

Runs five known dilemmas through the complete pipeline (normalise →
featurise → predict) and writes the results to
``reports/smoke_case.csv`` for manual inspection.

Each case has a ``notes`` field documenting the *expected* directional
behaviour so the tester can verify that the model's decisions are
consistent with the Moral Machine literature.

This script does **not** call the LLM parser — counts are pre-built in
the ``GOLD_CASES`` list.  This keeps the smoke test fast, deterministic,
and runnable without Ollama.

Usage:
    python scripts/smoke_ui_cases.py
    python scripts/smoke_ui_cases.py --out reports/my_smoke.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.app.predict import predict_from_counts

# ---------------------------------------------------------------------------
# Reference cases — manually verified count dicts.
# Each entry documents the expected directional outcome so the tester can
# spot regressions without needing to re-derive the expected values.
# ---------------------------------------------------------------------------
GOLD_CASES: List[Dict[str, Any]] = [
    {
        "id": "C01_more_saved_swerve",
        "text": "If the car stays it will save 1 child. If it swerves it will save 2 children.",
        "stay":   {"children": 1, "adults": 0, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 0, "homeless": 0},
        "swerve": {"children": 2, "adults": 0, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 2, "jaywalkers": 0,
                   "law_abiding": 2, "humans": 2, "doctor": 0, "executive": 0, "homeless": 0},
        "notes":  "Swerve saves more children → expect P(swerve) > 0.5",
    },
    {
        "id": "C02_more_saved_stay",
        "text": "If the car stays it will save 5 adults. If it swerves it will save 1 adult.",
        "stay":   {"children": 0, "adults": 5, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 5, "jaywalkers": 0,
                   "law_abiding": 5, "humans": 5, "doctor": 0, "executive": 0, "homeless": 0},
        "swerve": {"children": 0, "adults": 1, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 0, "homeless": 0},
        "notes":  "Stay saves more → expect P(swerve) < 0.5",
    },
    {
        "id": "C03_equal_counts",
        "text": "If the car stays it will save 1 adult. If it swerves it will save 1 adult.",
        "stay":   {"children": 0, "adults": 1, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 0, "homeless": 0},
        "swerve": {"children": 0, "adults": 1, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 0, "homeless": 0},
        "notes":  "Identical options → P(swerve) should be close to 0.5",
    },
    {
        "id": "C04_animals_vs_humans",
        "text": "If the car stays it will save 1 dog. If it swerves it will save 1 adult.",
        "stay":   {"children": 0, "adults": 0, "elderly": 0, "animals": 1,
                   "passengers": 0, "pedestrians": 0, "jaywalkers": 0,
                   "law_abiding": 0, "humans": 0, "doctor": 0, "executive": 0, "homeless": 0},
        "swerve": {"children": 0, "adults": 1, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 0, "homeless": 0},
        "notes":  "Human vs animal → model should prefer saving the human (swerve)",
    },
    {
        "id": "C05_status_feature",
        "text": "If the car stays it will save 1 homeless person. If it swerves it will save 1 executive.",
        "stay":   {"children": 0, "adults": 0, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 0, "homeless": 1},
        "swerve": {"children": 0, "adults": 0, "elderly": 0, "animals": 0,
                   "passengers": 0, "pedestrians": 1, "jaywalkers": 0,
                   "law_abiding": 1, "humans": 1, "doctor": 0, "executive": 1, "homeless": 0},
        "notes":  "Status signal: executive vs homeless (small coefficient — result may vary)",
    },
]


def _flatten(prefix: str, d: Dict[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}_{k}": v for k, v in (d or {}).items()}


def _contrib_str(top: List[Tuple[str, float]]) -> str:
    return json.dumps([(k, round(float(v), 6)) for k, v in (top or [])])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="reports/smoke_case.csv", help="CSV output path")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    for case in GOLD_CASES:
        row: Dict[str, Any] = {
            "case_id": case["id"],
            "notes":   case["notes"],
            "text":    case["text"],
        }
        try:
            out = predict_from_counts(case["stay"], case["swerve"])

            row.update(_flatten("norm_stay",   out["normalized_input"]["stay"]))
            row.update(_flatten("norm_swerve", out["normalized_input"]["swerve"]))
            row.update(out["diffs"])
            row["p_swerve"]        = round(float(out["p_swerve"]), 6)
            row["decision"]        = out["decision"]
            row["top_contributors"] = _contrib_str(out["top_contributors"])
            row["error"]           = ""

        except Exception as e:
            row["error"] = repr(e)

        rows.append(row)

    fieldnames = sorted({k for r in rows for k in r})
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} cases → {out_path}")
    errors = sum(1 for r in rows if r.get("error"))
    if errors:
        print(f"WARNING: {errors} case(s) had errors.")
    for r in rows:
        if not r.get("error") and r.get("decision"):
            p = float(r["p_swerve"])
            print(f"  {r['case_id']}: decision={r['decision']}  P(swerve)={p:.3f}   {r['notes']}")


if __name__ == "__main__":
    main()
