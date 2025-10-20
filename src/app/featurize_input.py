from typing import Dict, List
import numpy as np

# Match the trained model's feature engineering
FALLBACK_ORDER: List[str] = [
    "diff_adults", "diff_animals", "diff_any_jaywalkers", "diff_any_law_abiding",
    "diff_children", "diff_doctor", "diff_elderly", "diff_executive",
    "diff_homeless", "diff_humans", "diff_passengers", "diff_pedestrians"
]

def to_diff_features(stay: Dict[str, int], swerve: Dict[str, int]) -> Dict[str, int]:
    return {
        "diff_children": swerve.get("children",0) - stay.get("childern", 0), "diff_adults": swerve.get("adults",0) - stay.get("adults", 0),
        "diff_elderly": swerve.get("elderly",0) - stay.get("elderly", 0), "diff_animals": swerve.get("animals",0) - stay.get("animals", 0), 
        "diff_any_law_abiding": swerve.get("law_abiding",0) - stay.get("law_abiding", 0), "diff_any_jaywalkers": swerve.get("jaywalkers",0) - stay.get("jaywalkers", 0),
        "diff_humans": swerve.get("humans",0) - stay.get("humans", 0), "diff_passengers": swerve.get("passengers",0) - stay.get("passengers", 0),
        "diff_pedestrians": swerve.get("pedestrians",0) - stay.get("pedestrians", 0), "diff_doctor": swerve.get("doctor",0) - stay.get("doctor", 0),
        "diff_executive": swerve.get("executive",0) - stay.get("executive", 0), "diff_homeless": swerve.get("homeless",0) - stay.get("homeless", 0)
    }

def to_model_row(feature_order: np.ndarray, diffs: Dict[str, int]) -> np.ndarray:
    # Convert diffs dict to model input row based on feature order.
    return np.array([diffs.get(k, 0) for k in feature_order], dtype = float).reshape(1, -1)