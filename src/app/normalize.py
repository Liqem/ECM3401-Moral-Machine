def _fix_nonneg(x): 
    return {k: max(int(v or 0), 0) for k, v in x.items()}

def normalize_side(side: dict) -> dict:
    s = _fix_nonneg(side.copy())
    # humans = children + adults + elderly
    s["humans"] = s.get("children",0) + s.get("adults",0) + s.get("elderly",0)

    # passengers / pedestrians partition
    pas = s.get("passengers", 0)
    if pas > s["humans"]: pas = s["humans"]
    ped = s.get("pedestrians", 0)
    if pas + ped == 0:
        ped = s["humans"]
    else:
        ped = max(s["humans"] - pas, 0)
    s["passengers"], s["pedestrians"] = pas, ped

    # jaywalkers / law_abiding among pedestrians
    jay = min(s.get("jaywalkers", 0), ped)
    law = max(ped - jay, 0)
    s["jaywalkers"], s["law_abiding"] = jay, law
    return s

def normalize_counts(stay: dict, swerve: dict):
    return normalize_side(stay), normalize_side(swerve)
