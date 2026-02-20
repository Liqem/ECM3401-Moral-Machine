# scripts/build_cases_json.py
import csv, json
from src.app.llm_parser import parse_dilemma

rows = []
with open("reports/cases_experiment1.csv", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        counts = parse_dilemma(r["text"])
        rows.append({
            "id": r["id"],
            "text": r["text"],
            "stay": counts["stay"],
            "swerve": counts["swerve"],
        })

with open("reports/cases_experiment1.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
