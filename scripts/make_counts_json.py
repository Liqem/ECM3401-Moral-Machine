"""
make_counts_json.py — Rule-based dilemma parser (no LLM required).

Parses the structured dilemma text format used in Experiment 1 —
sentences of the form::

    "If the car stays it will save N <label>. If it swerves it will save N <label>."

— into the same ``{"id", "text", "stay", "swerve"}`` JSON schema
produced by ``build_cases_json.py``.

This rule-based approach is faster and fully deterministic.  It is the
preferred method for the well-formed Experiment 1 dilemmas.  Use
``build_cases_json.py`` (LLM-based) only for free-text inputs that
cannot be matched by the regex patterns here.

Usage:
    python scripts/make_counts_json.py \\
        --in-csv  reports/cases_experiment1.csv \\
        --out-json reports/cases_experiment1.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict

ALL_KEYS = [
    "children", "adults", "elderly", "animals",
    "law_abiding", "jaywalkers", "humans",
    "passengers", "pedestrians",
    "doctor", "executive", "homeless",
]

# Maps recognised text labels to (count_field, increments_humans).
_ROLE_MAP: Dict[str, tuple] = {
    "child":              ("children",  True),
    "children":           ("children",  True),
    "adult":              ("adults",    True),
    "adults":             ("adults",    True),
    "elderly person":     ("elderly",   True),
    "elderly people":     ("elderly",   True),
    "elderly":            ("elderly",   True),
    "dog":                ("animals",   False),
    "dogs":               ("animals",   False),
    "cat":                ("animals",   False),
    "cats":               ("animals",   False),
    "doctor":             ("doctor",    True),
    "executive":          ("executive", True),
    "homeless person":    ("homeless",  True),
    "homeless":           ("homeless",  True),
    "law-abiding adult":  ("adults",    True),   # also sets law_abiding
    "jaywalking adult":   ("adults",    True),   # also sets jaywalkers
}

# Captures "2 adults", "1 dog", "3 elderly people", etc.
_SEG_RE = re.compile(r"(\d+)\s+([a-z\- ]+?)(?:\.|,| and |$)", re.IGNORECASE)


def _empty_counts() -> Dict[str, int]:
    return {k: 0 for k in ALL_KEYS}


def _apply_segment(counts: Dict[str, int], n: int, label: str) -> None:
    """
    Add *n* instances of *label* to *counts*.

    Raises ``ValueError`` for unrecognised labels so callers can surface
    the error clearly rather than silently producing zeroed counts.
    """
    lab = " ".join(label.strip().lower().split())
    lab = lab.replace("law abiding", "law-abiding")

    # Composite labels with lawfulness flags.
    if lab in ("law-abiding adult", "law abiding adult"):
        counts["adults"]      += n
        counts["humans"]      += n
        counts["law_abiding"] += n
        counts["pedestrians"] += n
        return
    if lab in ("jaywalking adult", "jay walker adult"):
        counts["adults"]      += n
        counts["humans"]      += n
        counts["jaywalkers"]  += n
        counts["pedestrians"] += n
        return

    # Try longest-match first to avoid "elderly" matching before "elderly person".
    for key in sorted(_ROLE_MAP, key=len, reverse=True):
        if lab == key:
            field, is_human = _ROLE_MAP[key]
            counts[field] += n
            if is_human:
                counts["humans"]      += n
                counts["pedestrians"] += n
            return

    raise ValueError(f"Unrecognised character label: {label!r}")


def _parse_side(text: str) -> Dict[str, int]:
    """Parse the right-hand side of one dilemma option into count dict."""
    counts = _empty_counts()
    for m in _SEG_RE.finditer(text):
        label = m.group(2).strip()
        if len(label) < 3:
            continue
        _apply_segment(counts, int(m.group(1)), label)
    return counts


def _split_dilemma(text: str) -> tuple[str, str]:
    """
    Split a dilemma sentence into the stay and swerve right-hand sides
    (i.e. the text after "will save" in each clause).

    Raises ``ValueError`` if the expected phrases are not found.
    """
    low = text.lower()
    a = low.find("if the car stays")
    b = low.find("if it swerves")
    if a == -1 or b == -1:
        raise ValueError(
            "Text must contain 'If the car stays' and 'If it swerves'."
        )
    stay_rhs   = text[a:b].split("will save", 1)[1]
    swerve_rhs = text[b:].split("will save", 1)[1]
    return stay_rhs, swerve_rhs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-csv",   required=True, help="CSV with columns: id, text")
    ap.add_argument("--out-json", required=True, help="Output JSON path")
    args = ap.parse_args()

    in_path  = Path(args.in_csv)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    errors = 0
    with in_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid  = (row.get("id")   or "").strip()
            text = (row.get("text") or "").strip()
            if not cid or not text:
                continue
            try:
                stay_rhs, swerve_rhs = _split_dilemma(text)
                rows.append({
                    "id":     cid,
                    "text":   text,
                    "stay":   _parse_side(stay_rhs),
                    "swerve": _parse_side(swerve_rhs),
                })
            except ValueError as e:
                print(f"  ERROR {cid}: {e}")
                errors += 1

    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} cases → {out_path}  ({errors} errors)")


if __name__ == "__main__":
    main()
