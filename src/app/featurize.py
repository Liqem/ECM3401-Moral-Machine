"""
featurize.py — Convert normalised count dicts into model input features.

The logistic regression model is trained on *difference* features
(swerve − stay) rather than raw counts.  A positive value for
``diff_children``, for example, means more children are saved by
swerving than by staying, which increases P(swerve).

Using differences rather than raw counts means the model learns
*relative* moral preferences, not absolute numbers, so it generalises
across dilemmas of varying scale.
"""
from __future__ import annotations

from typing import Dict


def featurize_input(stay: Dict[str, int], swerve: Dict[str, int]) -> Dict[str, int]:
    """
    Build the 12-feature difference vector used by the logistic model.

    Both *stay* and *swerve* must already be normalised (see
    ``normalize.normalize_side``).  Each feature is computed as::

        diff_<name> = swerve[<name>] - stay[<name>]

    The two binary lawfulness features use indicator encoding so that a
    single jaywalker on either side has the same weight regardless of
    count—consistent with how the Moral Machine dataset treats lawfulness
    as a categorical attribute.

    Parameters
    ----------
    stay:
        Normalised count dict for the stay option.
    swerve:
        Normalised count dict for the swerve option.

    Returns
    -------
    Dict[str, int]
        Feature dict with all 12 ``diff_*`` keys.
    """

    def g(d: Dict[str, int], k: str) -> int:
        v = d.get(k, 0)
        return int(v) if v is not None else 0

    return {
        "diff_adults":         g(swerve, "adults")    - g(stay, "adults"),
        "diff_animals":        g(swerve, "animals")   - g(stay, "animals"),
        "diff_children":       g(swerve, "children")  - g(stay, "children"),
        "diff_doctor":         g(swerve, "doctor")    - g(stay, "doctor"),
        "diff_elderly":        g(swerve, "elderly")   - g(stay, "elderly"),
        "diff_executive":      g(swerve, "executive") - g(stay, "executive"),
        "diff_homeless":       g(swerve, "homeless")  - g(stay, "homeless"),
        "diff_humans":         g(swerve, "humans")    - g(stay, "humans"),
        "diff_passengers":     g(swerve, "passengers")- g(stay, "passengers"),
        "diff_pedestrians":    g(swerve, "pedestrians")-g(stay, "pedestrians"),
        "diff_any_jaywalkers": int(g(swerve, "jaywalkers") > 0) - int(g(stay, "jaywalkers") > 0),
        "diff_any_law_abiding":int(g(swerve, "law_abiding") > 0) - int(g(stay, "law_abiding") > 0),
    }
