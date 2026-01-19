# src/app/normalize.py
def _nz(x):  # coerce to non-negative int
    try:
        return max(int(x), 0)
    except Exception:
        return 0

def _fix_nonneg(d: dict) -> dict:
    return {k: _nz(v) for k, v in d.items()}

def normalize_side(side: dict) -> dict:
    """
    Enforce internal consistency on one option (stay/swerve):
    - humans = children + adults + elderly
    - passengers <= humans
    - pedestrians = max(humans - passengers, jaywalkers)  (jaywalkers are pedestrians)
    - jaywalkers <= pedestrians
    - law_abiding = max(pedestrians - jaywalkers, 0)
    """
    s = _fix_nonneg(side or {})

    # 1) Recompute humans from components (ignore any LLM-provided 'humans')
    children  = _nz(s.get("children", 0))
    adults    = _nz(s.get("adults", 0))
    elderly   = _nz(s.get("elderly", 0))
    humans    = children + adults + elderly

    # 2) Passengers: clamp to humans
    passengers_req = _nz(s.get("passengers", 0))
    passengers = min(passengers_req, humans)

    # 3) Jaywalkers: we'll clamp after pedestrians is computed
    jaywalkers_req = _nz(s.get("jaywalkers", 0))
    
    # 4) Pedestrians: non-passenger humans (humans - passengers, clamped at 0).
    #    Ignore any provided 'pedestrians'; jaywalkers are clamped to this later.
    pedestrians = max(humans - passengers, 0)

    # 5) Now clamp jaywalkers to pedestrians and compute law_abiding
    jaywalkers = min(jaywalkers_req, pedestrians)
    law_abiding = max(pedestrians - jaywalkers, 0)

    # Animals/roles just non-negative integers
    animals   = _nz(s.get("animals", 0))
    doctor    = _nz(s.get("doctor", 0))
    executive = _nz(s.get("executive", 0))
    homeless  = _nz(s.get("homeless", 0))

    return {
        "children": children, "adults": adults, "elderly": elderly, "animals": animals,
        "law_abiding": law_abiding, "jaywalkers": jaywalkers, "humans": humans,
        "passengers": passengers, "pedestrians": pedestrians,
        "doctor": doctor, "executive": executive, "homeless": homeless,
    }

def normalize_counts(stay: dict, swerve: dict):
    return normalize_side(stay), normalize_side(swerve)
