"""
build_cases_json.py — Build cases_experiment1.json from the source CSV.

This is a one-shot utility script: it reads the plain-text dilemma
descriptions from ``reports/cases_experiment1.csv`` (columns: id, text),
uses the LLM parser to extract saved-character counts for each option,
and writes the structured result to ``reports/cases_experiment1.json``.

The JSON file is committed to the repository so the Streamlit app and
Experiment 1 comparison script can run without re-querying the LLM.

Usage:
    python scripts/build_cases_json.py

Requirements:
    Ollama must be running locally with llama3:instruct available.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.app.llm_parser import parse_dilemma

IN_CSV  = Path("reports/cases_experiment1.csv")
OUT_JSON = Path("reports/cases_experiment1.json")


def main() -> None:
    rows = []
    with IN_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid  = row["id"].strip()
            text = row["text"].strip()
            print(f"Parsing {cid}...", flush=True)
            counts = parse_dilemma(text)
            rows.append({
                "id":     cid,
                "text":   text,
                "stay":   counts["stay"],
                "swerve": counts["swerve"],
            })

    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} cases → {OUT_JSON}")


if __name__ == "__main__":
    main()
