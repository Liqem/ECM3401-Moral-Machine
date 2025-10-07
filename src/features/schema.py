FEATURE_KEYS = [
    "children","adults","elderly","humans","animals",
    "passengers","pedestrians",
    "any_jaywalkers","any_law_abiding",
    "doctor","executive","homeless"
]

def diff_features(option_stay: dict, option_swerve: dict) -> dict:
    """Return swerve - stay for each key, defaulting missing keys to 0."""
    return {f"diff_{k}": int(option_swerve.get(k,0)) - int(option_stay.get(k,0))
            for k in FEATURE_KEYS}
