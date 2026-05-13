"""
test_normalize.py — Unit tests for src/app/normalize.py

Covers the four clamping invariants documented in Section 6.1 of the
dissertation: passenger overflow, children+adults exceeding humans,
jaywalkers exceeding pedestrians, and the zero-total edge case.

Run with:
    pytest tests/
"""
from __future__ import annotations

from src.app.normalize import normalize_side, normalize_counts


# ---------------------------------------------------------------------------
# Invariant 1: humans = children + adults + elderly
# ---------------------------------------------------------------------------

def test_humans_recomputed_from_components() -> None:
    """An incorrect 'humans' total is recomputed from its components."""
    side = {"children": 2, "adults": 1, "elderly": 0, "humans": 99}
    out  = normalize_side(side)
    assert out["humans"] == 3


def test_humans_zero_when_all_components_zero() -> None:
    side = {"children": 0, "adults": 0, "elderly": 0}
    out  = normalize_side(side)
    assert out["humans"] == 0


# ---------------------------------------------------------------------------
# Invariant 2: passengers <= humans
# ---------------------------------------------------------------------------

def test_passenger_overflow_clamped_to_humans() -> None:
    """If passengers exceed humans, the normaliser clamps to humans."""
    side = {"children": 0, "adults": 1, "elderly": 0, "passengers": 5}
    out  = normalize_side(side)
    assert out["passengers"] <= out["humans"]
    assert out["passengers"] == 1


def test_passengers_zero_when_no_humans() -> None:
    """No humans => no passengers, regardless of input."""
    side = {"children": 0, "adults": 0, "elderly": 0, "passengers": 4}
    out  = normalize_side(side)
    assert out["passengers"] == 0


# ---------------------------------------------------------------------------
# Invariant 3: jaywalkers + law_abiding = pedestrians
# ---------------------------------------------------------------------------

def test_jaywalker_overflow_clamped_to_pedestrians() -> None:
    """jaywalkers cannot exceed pedestrians."""
    side = {"children": 0, "adults": 2, "elderly": 0,
            "passengers": 0, "jaywalkers": 99}
    out  = normalize_side(side)
    assert out["jaywalkers"] <= out["pedestrians"]


def test_law_abiding_partition_consistent() -> None:
    """law_abiding + jaywalkers must equal pedestrians."""
    side = {"children": 1, "adults": 2, "elderly": 0,
            "passengers": 0, "jaywalkers": 1}
    out  = normalize_side(side)
    assert out["law_abiding"] + out["jaywalkers"] == out["pedestrians"]


# ---------------------------------------------------------------------------
# Invariant 4: zero-total edge case
# ---------------------------------------------------------------------------

def test_empty_dict_returns_all_zeros() -> None:
    """An empty input produces a fully-populated zero dict."""
    out = normalize_side({})
    expected_keys = {
        "children", "adults", "elderly", "animals",
        "law_abiding", "jaywalkers", "humans",
        "passengers", "pedestrians",
        "doctor", "executive", "homeless",
    }
    assert set(out.keys()) == expected_keys
    assert all(v == 0 for v in out.values())


def test_none_input_returns_all_zeros() -> None:
    """A None input is treated as empty rather than raising."""
    out = normalize_side(None)
    assert all(v == 0 for v in out.values())


# ---------------------------------------------------------------------------
# Coercion: non-numeric and negative inputs
# ---------------------------------------------------------------------------

def test_negative_counts_clamped_to_zero() -> None:
    """Negative inputs are coerced to zero by _nz."""
    side = {"children": -3, "adults": -1}
    out  = normalize_side(side)
    assert out["children"] == 0
    assert out["adults"]   == 0


def test_non_numeric_input_handled_gracefully() -> None:
    """Non-numeric values are coerced to zero, not raised."""
    side = {"children": "five", "adults": None, "elderly": 2.7}
    out  = normalize_side(side)
    # "five" -> 0, None -> 0, 2.7 -> 2 (int truncation)
    assert out["children"] == 0
    assert out["adults"]   == 0
    assert out["elderly"]  == 2


# ---------------------------------------------------------------------------
# Pair-level helper
# ---------------------------------------------------------------------------

def test_normalize_counts_returns_both_sides() -> None:
    stay   = {"children": 1, "adults": 0, "elderly": 0}
    swerve = {"children": 0, "adults": 2, "elderly": 0}
    s_out, w_out = normalize_counts(stay, swerve)
    assert s_out["humans"] == 1
    assert w_out["humans"] == 2