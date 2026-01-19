from typing import Dict, List
import numpy as np

FALLBACK_ORDER: List[str] = [
    "diff_adults", "diff_animals", "diff_any_jaywalkers", "diff_any_law_abiding",
    "diff_children", "diff_doctor", "diff_elderly", "diff_executive",
    "diff_homeless", "diff_humans", "diff_passengers", "diff_pedestrians",
]

def to_diff_features(stay: Dict[str, int], swerve: Dict[str, int]) -> Dict[str, int]:
    # Convert counts -> “any” flags for jaywalkers / law-abiding to match training features
    stay_any_j   = int(stay.get("jaywalkers", 0)   > 0)
    swerve_any_j = int(swerve.get("jaywalkers", 0) > 0)
    stay_any_l   = int(stay.get("law_abiding", 0)  > 0)
    swerve_any_l = int(swerve.get("law_abiding",0) > 0)

    return {
        "diff_children":  swerve.get("children", 0)   - stay.get("children", 0),
        "diff_adults":    swerve.get("adults", 0)     - stay.get("adults", 0),
        "diff_elderly":   swerve.get("elderly", 0)    - stay.get("elderly", 0),
        "diff_animals":   swerve.get("animals", 0)    - stay.get("animals", 0),
        "diff_any_law_abiding":  swerve_any_l - stay_any_l,
        "diff_any_jaywalkers":   swerve_any_j - stay_any_j,
        "diff_humans":    swerve.get("humans", 0)     - stay.get("humans", 0),
        "diff_passengers":swerve.get("passengers", 0) - stay.get("passengers", 0),
        "diff_pedestrians":swerve.get("pedestrians",0)- stay.get("pedestrians", 0),
        "diff_doctor":    swerve.get("doctor", 0)     - stay.get("doctor", 0),
        "diff_executive": swerve.get("executive", 0)  - stay.get("executive", 0),
        "diff_homeless":  swerve.get("homeless", 0)   - stay.get("homeless", 0),
    }

def to_model_row(feature_order: np.ndarray, diffs: Dict[str, int]) -> np.ndarray:
    return np.array([diffs.get(k, 0) for k in feature_order], dtype=float).reshape(1, -1)
