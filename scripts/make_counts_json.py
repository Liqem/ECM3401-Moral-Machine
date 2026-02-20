from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ALL_KEYS = [
    "children", "adults", "elderly", "animals",
    "law_abiding", "jaywalkers", "humans",
    "passengers", "pedestrians",
    "doctor", "executive", "homeless",
]

ROLE_MAP = {
    "child": ("children", 1),
    "children": ("children", 1),
    "adult": ("adults", 1),
    "adults": ("adults", 1),
    "elderly person": ("elderly", 1),
    "elderly people": ("elderly", 1),
    "elderly": ("elderly", 1),
    "dog": ("animals", 1),
    "dogs": ("animals", 1),
    "cat": ("animals", 1),
    "cats": ("animals", 1),
    "doctor": ("doctor", 1),
    "executive": ("executive", 1),
    "homeless person": ("homeless", 1),
    "homeless": ("homeless", 1),
    "law-abiding adult": ("adults", 1),   # still an adult, but also law_abiding
    "jaywalking adult": ("adults", 1),    # still an adult, but also jaywalkers
}

# captures segments like: "2 adults" or "1 adult and 1 dog"
SEG_RE = re.compile(r"(\d+)\s+([a-z\- ]+?)(?:\.|,| and |$)", re.IGNORECASE)

def empty_counts():
    return {k: 0 for k in ALL_KEYS}

def apply_segment(counts: dict, n: int, label: str):
    lab = " ".join(label.strip().lower().split())

    # handle special composite labels first
    if lab == "law-abiding adult" or lab == "law abiding adult":
        counts["adults"] += n
        counts["humans"] += n
        counts["law_abiding"] += n
        counts["pedestrians"] += n
        return
    if lab == "jaywalking adult" or lab == "jay walker adult":
        counts["adults"] += n
        counts["humans"] += n
        counts["jaywalkers"] += n
        counts["pedestrians"] += n
        return

    # normalize some phrases
    lab = lab.replace("law abiding", "law-abiding")

    # try direct matches in ROLE_MAP keys by longest-first
    for key in sorted(ROLE_MAP.keys(), key=len, reverse=True):
        if lab == key:
            attr, mult = ROLE_MAP[key]
            counts[attr] += n * mult
            # humans bucket if human categories
            if attr in ("children", "adults", "elderly", "doctor", "executive", "homeless"):
                counts["humans"] += n
            # animals don’t add to humans
            # assume all described individuals are pedestrians in your current dataset
            counts["pedestrians"] += n
            return

    raise ValueError(f"Unknown segment label: {label!r}")

def parse_side(text: str) -> dict:
    counts = empty_counts()
    # find all "N label" chunks
    for m in SEG_RE.finditer(text):
        n = int(m.group(1))
        label = m.group(2)
        # SEG_RE is permissive; ignore junk labels that are empty/very short
        if not label or len(label.strip()) < 3:
            continue
        apply_segment(counts, n, label)
    return counts

def split_dilemma(text: str) -> tuple[str, str]:
    t = text.strip()
    low = t.lower()
    a = low.find("if the car stays")
    b = low.find("if it swerves")
    if a == -1 or b == -1:
        raise ValueError("Text must contain 'If the car stays' and 'If it swerves'.")

    stay_part = t[a:b]
    swerve_part = t[b:]
    # keep only right-hand side after "will save"
    stay_rhs = stay_part.split("will save", 1)[1]
    swerve_rhs = swerve_part.split("will save", 1)[1]
    return stay_rhs, swerve_rhs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True, help="CSV with columns: id,text")
    ap.add_argument("--out-json", required=True, help="Output JSON path")
    args = ap.parse_args()

    in_path = Path(args.in_csv)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with in_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            cid = (row.get("id") or "").strip()
            text = (row.get("text") or "").strip()
            if not cid or not text:
                continue

            stay_rhs, swerve_rhs = split_dilemma(text)
            stay = parse_side(stay_rhs)
            swerve = parse_side(swerve_rhs)

            # ensure humans is consistent for the 3 base age groups
            # (doctor/executive/homeless already added above)
            rows.append({"id": cid, "text": text, "stay": stay, "swerve": swerve})

    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} cases -> {out_path}")

if __name__ == "__main__":
    main()
