"""
test_featurize.py — Unit tests for src/app/featurize.py

Verifies that the difference-vector encoding is correct for all 12
features and that binary lawfulness features use indicator (>0) encoding
rather than count differences.

Run with:
    pytest tests/
"""
from __future__ import annotations

from src.app.featurize import featurize_input


def _empty_side() -> dict:
    return {
        "children": 0, "adults": 0, "elderly": 0, "animals": 0,
        "law_abiding": 0, "jaywalkers": 0, "humans": 0,
        "passengers": 0, "pedestrians": 0,
        "doctor": 0, "executive": 0, "homeless": 0,
    }


# ---------------------------------------------------------------------------
# Count-based difference features
# ---------------------------------------------------------------------------

def test_diff_children_positive_when_more_on_swerve() -> None:
    stay   = _empty_side()
    swerve = {**_empty_side(), "children": 3}
    diffs  = featurize_input(stay, swerve)
    assert diffs["diff_children"] == 3


def test_diff_children_negative_when_more_on_stay() -> None:
    stay   = {**_empty_side(), "children": 5}
    swerve = {**_empty_side(), "children": 1}
    diffs  = featurize_input(stay, swerve)
    assert diffs["diff_children"] == -4


def test_all_count_diffs_zero_when_sides_identical() -> None:
    side  = {**_empty_side(), "children": 2, "adults": 1, "humans": 3}
    diffs = featurize_input(side, side)
    for k, v in diffs.items():
        assert v == 0, f"expected 0 for {k}, got {v}"


# ---------------------------------------------------------------------------
# Binary indicator features (lawfulness)
# ---------------------------------------------------------------------------

def test_diff_any_jaywalkers_uses_indicator_not_count() -> None:
    """A side with 5 jaywalkers and one with 1 jaywalker should both
    indicate +1, not +4 — encoding is presence, not count."""
    stay   = _empty_side()
    swerve = {**_empty_side(), "jaywalkers": 5}
    diffs  = featurize_input(stay, swerve)
    assert diffs["diff_any_jaywalkers"] == 1

    swerve_one = {**_empty_side(), "jaywalkers": 1}
    diffs_one  = featurize_input(stay, swerve_one)
    assert diffs_one["diff_any_jaywalkers"] == 1


def test_diff_any_jaywalkers_zero_when_both_sides_have_some() -> None:
    stay   = {**_empty_side(), "jaywalkers": 2}
    swerve = {**_empty_side(), "jaywalkers": 3}
    diffs  = featurize_input(stay, swerve)
    assert diffs["diff_any_jaywalkers"] == 0


def test_diff_any_law_abiding_uses_indicator_not_count() -> None:
    stay   = _empty_side()
    swerve = {**_empty_side(), "law_abiding": 4}
    diffs  = featurize_input(stay, swerve)
    assert diffs["diff_any_law_abiding"] == 1


# ---------------------------------------------------------------------------
# Schema completeness
# ---------------------------------------------------------------------------

def test_output_has_exactly_twelve_features() -> None:
    diffs = featurize_input(_empty_side(), _empty_side())
    expected = {
        "diff_adults", "diff_animals", "diff_children", "diff_doctor",
        "diff_elderly", "diff_executive", "diff_homeless", "diff_humans",
        "diff_passengers", "diff_pedestrians",
        "diff_any_jaywalkers", "diff_any_law_abiding",
    }
    assert set(diffs.keys()) == expected
    assert len(diffs) == 12


def test_missing_keys_treated_as_zero() -> None:
    """If an input dict omits a key, the corresponding diff is zero."""
    stay   = {"children": 2}                 # only one key supplied
    swerve = {"children": 2}
    diffs  = featurize_input(stay, swerve)
    assert diffs["diff_children"] == 0
    # Other features default to 0 - 0 = 0
    assert diffs["diff_adults"]  == 0
    assert diffs["diff_animals"] == 0