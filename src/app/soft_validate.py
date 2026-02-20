# src/app/soft_validate.py
from __future__ import annotations
from typing import Dict, List, Tuple

FIELDS = ["children","adults","elderly","animals","law_abiding","jaywalkers",
          "humans","passengers","pedestrians","doctor","executive","homeless"]

def _nz(x) -> int:
    try:
        return max(int(x), 0)
    except Exception:
        return 0

def validate_side(side: Dict) -> List[str]:
    """
    Soft checks only (warnings), because normalize_side() will fix inconsistencies.
    """
    s = {k: _nz(side.get(k, 0)) for k in FIELDS}
    warns: List[str] = []

    base_h = s["children"] + s["adults"] + s["elderly"]
    if s["humans"] != 0 and s["humans"] != base_h:
        warns.append(f"humans={s['humans']} but children+adults+elderly={base_h} (normaliser will overwrite humans).")

    if s["passengers"] > s["humans"]:
        warns.append(f"passengers={s['passengers']} > humans={s['humans']} (normaliser will clamp passengers).")

    if s["pedestrians"] > s["humans"]:
        warns.append(f"pedestrians={s['pedestrians']} > humans={s['humans']} (normaliser will recompute pedestrians).")

    if s["jaywalkers"] > s["pedestrians"]:
        warns.append(f"jaywalkers={s['jaywalkers']} > pedestrians={s['pedestrians']} (normaliser will clamp jaywalkers).")

    if s["law_abiding"] + s["jaywalkers"] > s["pedestrians"]:
        warns.append("law_abiding + jaywalkers > pedestrians (normaliser will recompute law_abiding/jaywalkers partition).")

    # Optional: if user is trying to fully specify partition, highlight mismatch
    if s["humans"] and (s["passengers"] + s["pedestrians"] != s["humans"]):
        warns.append("passengers + pedestrians != humans (normaliser will recompute partition).")

    return warns

def validate_counts(stay: Dict, swerve: Dict) -> Tuple[List[str], List[str]]:
    return validate_side(stay), validate_side(swerve)
