"""
soft_validate.py — Pre-normalisation consistency warnings.

This module raises *warnings*, not errors.  ``normalize.normalize_side``
will silently fix every inconsistency listed here.  Surfacing them to
the user first (in the Streamlit predictor tab) keeps the pipeline
transparent: the researcher can see what the normaliser changed rather
than having corrections happen invisibly.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from src.app.normalize import _nz

FIELDS = [
    "children", "adults", "elderly", "animals",
    "law_abiding", "jaywalkers", "humans",
    "passengers", "pedestrians",
    "doctor", "executive", "homeless",
]


def validate_side(side: Dict) -> List[str]:
    """
    Return a list of human-readable warning strings for one dilemma option.

    Checks four consistency conditions that the normaliser will correct.
    An empty list means the input is already internally consistent.
    """
    s = {k: _nz(side.get(k, 0)) for k in FIELDS}
    warns: List[str] = []

    base_h = s["children"] + s["adults"] + s["elderly"]
    if s["humans"] != 0 and s["humans"] != base_h:
        warns.append(
            f"humans={s['humans']} but children+adults+elderly={base_h} "
            "(normaliser will recompute humans)."
        )

    if s["passengers"] > s["humans"]:
        warns.append(
            f"passengers={s['passengers']} > humans={s['humans']} "
            "(normaliser will clamp passengers)."
        )

    if s["pedestrians"] > s["humans"]:
        warns.append(
            f"pedestrians={s['pedestrians']} > humans={s['humans']} "
            "(normaliser will recompute pedestrians)."
        )

    if s["jaywalkers"] > s["pedestrians"]:
        warns.append(
            f"jaywalkers={s['jaywalkers']} > pedestrians={s['pedestrians']} "
            "(normaliser will clamp jaywalkers)."
        )

    if s["law_abiding"] + s["jaywalkers"] > s["pedestrians"]:
        warns.append(
            "law_abiding + jaywalkers > pedestrians "
            "(normaliser will recompute partition)."
        )

    if s["humans"] and (s["passengers"] + s["pedestrians"] != s["humans"]):
        warns.append(
            "passengers + pedestrians != humans "
            "(normaliser will recompute partition)."
        )

    return warns


def validate_counts(stay: Dict, swerve: Dict) -> Tuple[List[str], List[str]]:
    """Return ``(stay_warnings, swerve_warnings)`` for both dilemma sides."""
    return validate_side(stay), validate_side(swerve)
