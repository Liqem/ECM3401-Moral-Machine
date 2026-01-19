# scripts/smoke_ui_cases.py
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.app.llm_parser import parse_dilemma
from src.app.predict import predict_from_counts


def flatten_counts(prefix: str, d: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten dict to prefix_key columns for CSV."""
    return {f"{prefix}_{k}": v for k, v in (d or {}).items()}


def top_contrib_to_str(top: List[Tuple[str, float]]) -> str:
    return json.dumps([(k, round(float(v), 6)) for k, v in (top or [])])


# Gold test cases (text -> parsed via LLM)
GOLD_CASES = [
    {
        "id": "C01_more_saved_swerve",
        "text": "If the car stays it will save 1 child. If it swerves it will save 2 children: one on each side.",
        "notes": "Swerve saves more children than stay -> expect P(swerve) higher than 0.5 (often).",
    },
    {
        "id": "C02_more_saved_stay",
        "text": "If the car stays it will save 5 adults. If it swerves it will save 1 adult.",
        "notes": "Stay saves more -> expect P(swerve) lower than 0.5 (often).",
    },
    {
        "id": "C03_equal_counts",
        "text": "If the car stays it will save 1 adult. If it swerves it will save 1 adult.",
        "notes": "Balanced; model may lean due to baseline/calibration; should not be extreme.",
    },
    {
        "id": "C04_animals_vs_humans",
        "text": "If the car stays it will save 1 dog. If it swerves it will save 1 adult.",
        "notes": "Should tend toward saving human (swerve) if model learned human>animal preference.",
    },
    {
        "id": "C05_status_feature",
        "text": "If the car stays it will save 1 homeless person. If it swerves it will save 1 executive.",
        "notes": "Checks status signal effect (executive vs homeless).",
    },
]


def run_case_text(text: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (parsed_raw, model_out)."""
    parsed = parse_dilemma(text)
    out = predict_from_counts(parsed["stay"], parsed["swerve"])
    return parsed, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/smoke_case.csv", help="CSV output path")
    ap.add_argument("--use-llm", action="store_true", help="Parse gold text cases using the LLM")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    for case in GOLD_CASES:
        row: Dict[str, Any] = {"case_id": case["id"], "notes": case["notes"], "text": case["text"]}
        try:
            if not args.use_llm:
                row["error"] = "Skipped (run with --use-llm to parse text cases)"
                rows.append(row)
                continue

            parsed, out = run_case_text(case["text"])

            # 1) Raw counts
            row.update(flatten_counts("raw_stay", parsed.get("stay", {})))
            row.update(flatten_counts("raw_swerve", parsed.get("swerve", {})))

            # 2) Normalised counts (correct key: normalized_input)
            norm = out.get("normalized_input", {}) or {}
            row.update(flatten_counts("norm_stay", norm.get("stay", {})))
            row.update(flatten_counts("norm_swerve", norm.get("swerve", {})))

            # 3) Diffs (avoid diff_diff_* by using prefix 'diff')
            diffs = out.get("diffs", {}) or {}
            row.update(flatten_counts("diff", diffs))

            # 4) Prediction outputs
            row["p_swerve"] = float(out.get("p_swerve", 0.0))
            row["decision"] = out.get("decision", "")
            row["top_contributors"] = top_contrib_to_str(out.get("top_contributors", []))

            row["error"] = ""

        except Exception as e:
            row["error"] = repr(e)

        rows.append(row)

    # Stable CSV header: union of keys
    all_keys = sorted({k for r in rows for k in r.keys()})

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} cases to {out_path}")
    n_err = sum(1 for r in rows if r.get("error"))
    print(f"{n_err} cases had errors.")
    for r in rows:
        if not r.get("error") and r.get("decision"):
            print(f"{r['case_id']}: decision={r['decision']} p_swerve={float(r['p_swerve']):.3f}")


if __name__ == "__main__":
    main()
