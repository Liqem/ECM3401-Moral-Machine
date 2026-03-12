"""
normalize.py — Feature normalisation for the LR prediction pipeline.

Enforces four logical constraints on raw character counts before they
reach the model, preventing impossible inputs from silently corrupting
predictions:

    humans      = children + adults + elderly
    passengers  ≤ humans
    pedestrians = humans − passengers  (jaywalkers are a subset)
    law_abiding = pedestrians − jaywalkers
"""
from __future__ import annotations


def _nz(x) -> int:
    """Coerce *x* to a non-negative integer; return 0 on any failure."""
    try:
        return max(int(x), 0)
    except Exception:
        return 0


def normalize_side(side: dict) -> dict:
    """
    Return a normalised copy of one dilemma option (stay *or* swerve).

    The input *side* is a raw count dict, possibly produced by the LLM
    parser or entered manually.  All four constraints are recomputed from
    scratch so that any inconsistency in the input is resolved silently —
    the soft-validator in ``soft_validate.py`` surfaces warnings *before*
    this function is called if the caller wants them.

    Parameters
    ----------
    side:
        Dict with any subset of the recognised count keys.  Missing keys
        default to 0.

    Returns
    -------
    dict
        Fully normalised count dict with all 12 keys present.
    """
    s = {k: _nz(v) for k, v in (side or {}).items()}

    # 1. humans is always recomputed from its components so the LLM
    #    cannot pass a fabricated total that breaks downstream features.
    children  = _nz(s.get("children",  0))
    adults    = _nz(s.get("adults",    0))
    elderly   = _nz(s.get("elderly",   0))
    humans    = children + adults + elderly

    # 2. Passengers cannot exceed the total number of humans saved.
    passengers = min(_nz(s.get("passengers", 0)), humans)

    # 3. All non-passenger humans are pedestrians.
    pedestrians = max(humans - passengers, 0)

    # 4. Jaywalkers are a subset of pedestrians; law-abiding is the rest.
    jaywalkers  = min(_nz(s.get("jaywalkers", 0)), pedestrians)
    law_abiding = max(pedestrians - jaywalkers, 0)

    animals   = _nz(s.get("animals",   0))
    doctor    = _nz(s.get("doctor",    0))
    executive = _nz(s.get("executive", 0))
    homeless  = _nz(s.get("homeless",  0))

    return {
        "children":    children,
        "adults":      adults,
        "elderly":     elderly,
        "animals":     animals,
        "law_abiding": law_abiding,
        "jaywalkers":  jaywalkers,
        "humans":      humans,
        "passengers":  passengers,
        "pedestrians": pedestrians,
        "doctor":      doctor,
        "executive":   executive,
        "homeless":    homeless,
    }


def normalize_counts(stay: dict, swerve: dict) -> tuple[dict, dict]:
    """Normalise both sides of a dilemma and return ``(stay, swerve)``."""
    return normalize_side(stay), normalize_side(swerve)
