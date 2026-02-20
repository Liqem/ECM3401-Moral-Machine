# src/app/featurize.py
from __future__ import annotations
from typing import Dict

def featurize_input(stay: Dict[str, int], swerve: Dict[str, int]) -> Dict[str, int]:
    """
    Convert normalized counts into the feature dict expected by the LR pipeline.
    Features are diffs = (swerve - stay).
    """

    def g(d: Dict[str, int], k: str) -> int:
        v = d.get(k, 0)
        return int(v) if v is not None else 0

    feats: Dict[str, int] = {}

    feats["diff_adults"] = g(swerve, "adults") - g(stay, "adults")
    feats["diff_animals"] = g(swerve, "animals") - g(stay, "animals")
    feats["diff_children"] = g(swerve, "children") - g(stay, "children")
    feats["diff_doctor"] = g(swerve, "doctor") - g(stay, "doctor")
    feats["diff_elderly"] = g(swerve, "elderly") - g(stay, "elderly")
    feats["diff_executive"] = g(swerve, "executive") - g(stay, "executive")
    feats["diff_homeless"] = g(swerve, "homeless") - g(stay, "homeless")

    feats["diff_humans"] = g(swerve, "humans") - g(stay, "humans")
    feats["diff_passengers"] = g(swerve, "passengers") - g(stay, "passengers")
    feats["diff_pedestrians"] = g(swerve, "pedestrians") - g(stay, "pedestrians")

    feats["diff_any_jaywalkers"] = int(g(swerve, "jaywalkers") > 0) - int(g(stay, "jaywalkers") > 0)
    feats["diff_any_law_abiding"] = int(g(swerve, "law_abiding") > 0) - int(g(stay, "law_abiding") > 0)

    return feats
