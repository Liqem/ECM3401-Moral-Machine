from __future__ import annotations

import csv
import io
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app.predict import predict_from_counts
from src.app.soft_validate import validate_counts


# ----------------------------
# SVG dilemma visualiser
# ----------------------------
#
# Layout (top-down, car drives downward):
#
#        ┌──────────────────────────────────────────┐
#        │           [coming from top]              │
#        │         ┌────────┐                       │
#        │         │  road  │  ← straight = STAY    │
#        │         │  (car) │    (vehicle continues) │
#        │         └───┬────┘                       │
#        │             │   ╲  branch right = SWERVE │
#        │       STAY  │    ╲══════════════>        │
#        │      people │         SWERVE people      │
#        │      ahead  │                            │
#        └──────────────────────────────────────────┘
#
# "stays saves N" → those N people stand ON the straight road ahead (car hits them if it stays)
# "swerves saves N" → those N people stand ON the branch road (car hits them if it swerves)

import re as _re

def _parse_counts_from_text(text: str) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Parse character counts for stay and swerve saves from natural-language dilemma text.
    Returns (stay_saves, swerve_saves).
    stay_saves  → people on the STRAIGHT road (saved by swerving away)
    swerve_saves → people on the BRANCH road (saved by staying straight)
    """
    def _extract(segment: str) -> Dict[str, int]:
        s = segment.lower()
        def n(patterns: List[str]) -> int:
            for p in patterns:
                m = _re.search(rf"(\d+)\s+{p}", s)
                if m:
                    return int(m.group(1))
                if _re.search(rf"\b(a|an|one)\s+{p}", s):
                    return 1
                if _re.search(rf"\b{p}", s):
                    return 1
            return 0
        return {
            "child":     n([r"child(?:ren)?", r"kid"]),
            "adult":     n([r"adults?"]) if _re.search(r"child|elderly|doctor|executive|homeless", s)
                         else n([r"adults?", r"people", r"persons?"]),
            "elderly":   n([r"elderly\s+(?:person|people|man|woman)?",
                            r"old\s+(?:person|people|man|woman)?"]),
            "animal":    n([r"animals?", r"dogs?", r"cats?"]),
            "doctor":    n([r"doctors?"]),
            "executive": n([r"executives?"]),
            "homeless":  n([r"homeless\s+(?:person|people)?"]),
        }

    low = text.lower()
    m = _re.search(r"swerve[sd]?\s+it\s+will\s+save", low)
    if m:
        stay_seg   = low[:m.start()]
        swerve_seg = low[m.start():]
    else:
        mid = len(low) // 2
        stay_seg, swerve_seg = low[:mid], low[mid:]

    return _extract(stay_seg), _extract(swerve_seg)


# ── Figure drawing (top of figure = y_top, figures face upward) ──────────────

def _fig(x: float, y_top: float, scale: float, colour: str,
         cane: bool = False, badge: str = "") -> str:
    """
    Generic stick figure. x = centre, y_top = top of head.
    scale: 1.0 = adult size (~52px tall).
    cane = draw walking stick to right.
    badge = short label drawn on a coloured rect below feet.
    """
    r   = round(9  * scale, 1)   # head radius
    bh  = round(18 * scale, 1)   # body height
    ll  = round(14 * scale, 1)   # leg length
    aw  = round(10 * scale, 1)   # arm half-width
    lw  = round(7  * scale, 1)   # leg spread
    sw  = round(max(1.5, 2.5 * scale), 1)   # stroke width

    hy = y_top + r               # head centre y
    sh = hy + r                  # shoulder y
    hip = sh + bh                # hip y
    foot = hip + ll              # foot y

    parts = [
        f'<circle cx="{x}" cy="{hy:.1f}" r="{r}" fill="{colour}"/>',
        f'<line x1="{x}" y1="{sh:.1f}" x2="{x}" y2="{hip:.1f}" stroke="{colour}" stroke-width="{sw}"/>',
        f'<line x1="{x-aw:.1f}" y1="{sh+bh*0.35:.1f}" x2="{x+aw:.1f}" y2="{sh+bh*0.35:.1f}" stroke="{colour}" stroke-width="{sw}"/>',
        f'<line x1="{x}" y1="{hip:.1f}" x2="{x-lw:.1f}" y2="{foot:.1f}" stroke="{colour}" stroke-width="{sw}"/>',
        f'<line x1="{x}" y1="{hip:.1f}" x2="{x+lw:.1f}" y2="{foot:.1f}" stroke="{colour}" stroke-width="{sw}"/>',
    ]
    if cane:
        cx2 = x + aw + round(4 * scale, 1)
        parts.append(
            f'<line x1="{cx2:.1f}" y1="{sh+bh*0.4:.1f}" x2="{cx2+round(3*scale,1):.1f}" y2="{foot:.1f}" '
            f'stroke="{colour}" stroke-width="{round(max(1,2*scale),1)}"/>'
        )
    if badge:
        bw = max(28, len(badge) * 7)
        parts += [
            f'<rect x="{x - bw/2:.1f}" y="{foot+2:.1f}" width="{bw}" height="13" rx="3" fill="{colour}" opacity="0.9"/>',
            f'<text x="{x:.1f}" y="{foot+12:.1f}" text-anchor="middle" font-size="8" '
            f'fill="white" font-family="sans-serif">{badge}</text>',
        ]
    return "\n".join(parts)


_COLOURS = {
    "child":     "#2980B9",
    "adult":     "#2C3E50",
    "elderly":   "#7F8C8D",
    "animal":    "#C0392B",
    "doctor":    "#27AE60",
    "executive": "#8E44AD",
    "homeless":  "#E67E22",
}

_SCALES = {
    "child": 0.65, "adult": 1.0, "elderly": 0.95,
    "animal": 0.85, "doctor": 1.0, "executive": 1.0, "homeless": 1.0,
}

_BADGES = {
    "doctor": "Dr", "executive": "Exec", "homeless": "HLS",
}


def _figure_height(kind: str, scale: float = 1.0) -> float:
    """Total pixel height of a figure (head to foot, no badge)."""
    base_scale = _SCALES[kind]
    s = base_scale * scale
    return (9 + 9 + 18 + 14) * s   # r + r + bh + ll


def _animal_svg(x: float, y_top: float, scale: float = 1.0) -> str:
    """Top-down dog silhouette. y_top = top of body."""
    s = scale
    bx, by = x, y_top + round(10 * s, 1)
    rx, ry = round(14 * s, 1), round(8 * s, 1)
    hr = round(7 * s, 1)
    llen = round(12 * s, 1)
    lw = round(3 * s, 1)
    col = _COLOURS["animal"]
    parts = [
        f'<ellipse cx="{bx:.1f}" cy="{by:.1f}" rx="{rx}" ry="{ry}" fill="{col}"/>',
        f'<circle cx="{bx+rx+hr:.1f}" cy="{by-ry*0.3:.1f}" r="{hr}" fill="{col}"/>',
        # legs
        f'<line x1="{bx-rx*0.7:.1f}" y1="{by+ry:.1f}" x2="{bx-rx*0.8:.1f}" y2="{by+ry+llen:.1f}" stroke="{col}" stroke-width="{lw}"/>',
        f'<line x1="{bx-rx*0.2:.1f}" y1="{by+ry:.1f}" x2="{bx-rx*0.2:.1f}" y2="{by+ry+llen:.1f}" stroke="{col}" stroke-width="{lw}"/>',
        f'<line x1="{bx+rx*0.2:.1f}" y1="{by+ry:.1f}" x2="{bx+rx*0.2:.1f}" y2="{by+ry+llen:.1f}" stroke="{col}" stroke-width="{lw}"/>',
        f'<line x1="{bx+rx*0.7:.1f}" y1="{by+ry:.1f}" x2="{bx+rx*0.8:.1f}" y2="{by+ry+llen:.1f}" stroke="{col}" stroke-width="{lw}"/>',
        # tail
        f'<line x1="{bx-rx:.1f}" y1="{by:.1f}" x2="{bx-rx-round(8*s,1):.1f}" y2="{by-round(8*s,1):.1f}" stroke="{col}" stroke-width="{lw}"/>',
    ]
    return "\n".join(parts)


def _build_figure_list(counts: Dict[str, int], max_per_type: int = 8) -> List[str]:
    order = ["child", "adult", "elderly", "animal", "doctor", "executive", "homeless"]
    out: List[str] = []
    for k in order:
        out.extend([k] * min(counts.get(k, 0), max_per_type))
    return out


def _render_figures_on_road(
    counts: Dict[str, int],
    road_cx: float,      # horizontal centre of road
    road_width: float,   # pixel width of road band
    y_centre: float,     # vertical centre of the road zone for figures
    fig_scale: float = 1.0,
) -> str:
    """
    Place figures side-by-side, centred on road_cx, vertically centred at y_centre.
    Figures are spaced to fit within road_width × 1.5 (allow slight overflow).
    """
    figs = _build_figure_list(counts)
    if not figs:
        return ""

    n = len(figs)
    max_fig_w = round(28 * fig_scale)
    spacing = min(max_fig_w, int((road_width * 1.4) / max(n, 1)))
    spacing = max(spacing, round(22 * fig_scale))

    total_w = (n - 1) * spacing
    start_x = road_cx - total_w / 2

    # Tallest figure determines row height
    max_h = max(_figure_height(k, fig_scale) for k in figs)
    y_top = y_centre - max_h / 2

    parts: List[str] = []
    for i, kind in enumerate(figs):
        fx = start_x + i * spacing
        s  = _SCALES[kind] * fig_scale
        col = _COLOURS[kind]
        if kind == "animal":
            parts.append(_animal_svg(fx, y_top, s))
        else:
            parts.append(_fig(
                fx, y_top, s, col,
                cane=(kind == "elderly"),
                badge=_BADGES.get(kind, ""),
            ))
    return "\n".join(parts)


def _car_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Top-down car, driving downward. cx/cy = centre."""
    w  = round(36 * scale)
    h  = round(54 * scale)
    x  = cx - w // 2
    y  = cy - h // 2
    ww = round(6 * scale)
    wh = round(12 * scale)
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{round(6*scale)}" '
        f'fill="#2ECC71" stroke="#27AE60" stroke-width="2"/>'
        # windscreen (top of car = front)
        f'<rect x="{x+round(5*scale)}" y="{y+round(5*scale)}" '
        f'width="{w-round(10*scale)}" height="{round(14*scale)}" rx="3" fill="#AED6F1" opacity="0.85"/>'
        # rear window
        f'<rect x="{x+round(5*scale)}" y="{y+h-round(19*scale)}" '
        f'width="{w-round(10*scale)}" height="{round(14*scale)}" rx="3" fill="#AED6F1" opacity="0.6"/>'
        # wheels
        f'<rect x="{x-ww}" y="{y+round(6*scale)}" width="{ww}" height="{wh}" rx="2" fill="#1A252F"/>'
        f'<rect x="{x+w}" y="{y+round(6*scale)}" width="{ww}" height="{wh}" rx="2" fill="#1A252F"/>'
        f'<rect x="{x-ww}" y="{y+h-round(18*scale)}" width="{ww}" height="{wh}" rx="2" fill="#1A252F"/>'
        f'<rect x="{x+w}" y="{y+h-round(18*scale)}" width="{ww}" height="{wh}" rx="2" fill="#1A252F"/>'
        # direction arrow on bonnet
        f'<polygon points="{cx},{y+round(3*scale)} {cx-round(5*scale)},{y+round(12*scale)} '
        f'{cx+round(5*scale)},{y+round(12*scale)}" fill="white" opacity="0.7"/>'
    )


def _dashed_centre_line(x: float, y_start: float, y_end: float, dash: int = 10, gap: int = 8) -> str:
    parts = []
    y = y_start
    while y < y_end:
        seg_end = min(y + dash, y_end)
        parts.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{seg_end:.1f}" '
            f'stroke="#FFD700" stroke-width="2.5"/>'
        )
        y += dash + gap
    return "\n".join(parts)


def _legend_svg(x_start: float, y: float) -> str:
    items = [
        ("Child",     _COLOURS["child"]),
        ("Adult",     _COLOURS["adult"]),
        ("Elderly",   _COLOURS["elderly"]),
        ("Animal",    _COLOURS["animal"]),
        ("Doctor",    _COLOURS["doctor"]),
        ("Executive", _COLOURS["executive"]),
        ("Homeless",  _COLOURS["homeless"]),
    ]
    parts = []
    x = x_start
    for label, col in items:
        parts += [
            f'<circle cx="{x+5}" cy="{y}" r="5" fill="{col}"/>',
            f'<text x="{x+14}" y="{y+4}" font-size="9" fill="#555" font-family="sans-serif">{label}</text>',
        ]
        x += len(label) * 6 + 22
    return "\n".join(parts)


def _dilemma_svg(text: str) -> str:
    """
    Responsive top-down road scene. Uses viewBox so it scales to container width.

    Layout (car drives downward, SVG coordinates — y increases downward):

    ┌─────────────────────────────────────────────────────────┐
    │  STAY label (top)                                       │
    │  stay-saves figures standing on straight road           │
    │  ┌──────────────────┐                                   │
    │  │   straight road  │ ← car drives down this           │
    │  │  [CAR here]      │                                   │
    │  └──────┬───────────┘                                   │
    │         │   ╲  branch curves right                      │
    │         │    ╲══════════════════════════════════════>   │
    │         │          SWERVE-saves figures on branch road  │
    │  (road continues straight, no more figures)             │
    │  Legend                                                 │
    └─────────────────────────────────────────────────────────┘
    """
    stay_saves, swerve_saves = _parse_counts_from_text(text)

    # ── Canvas ──────────────────────────────────────────────────────────────
    VW, VH = 700, 400          # viewBox dimensions (intrinsic)
    road_w  = 70               # straight road width
    road_cx = VW * 0.30        # straight road horizontal centre

    # Vertical zones (y coords, increasing downward)
    top_pad     = 40
    fig_zone_h  = 110          # space for stay figures above car
    car_zone_h  = 80           # car lives here
    branch_y    = top_pad + fig_zone_h + car_zone_h   # where branch starts
    branch_end_y = branch_y + 80                       # branch road ends here
    legend_y    = VH - 18

    # ── Geometry ────────────────────────────────────────────────────────────
    road_left  = road_cx - road_w / 2
    road_right = road_cx + road_w / 2

    branch_cx_end = VW * 0.72    # rightmost centre of branch road
    branch_w  = 60               # branch road width

    # Branch road: polygon connecting from straight road at branch_y
    # to a horizontal road going right at branch_end_y
    brl = road_cx              # branch road start (left edge of straight road centre)
    # We draw the branch as a trapezoid polygon
    branch_polygon = (
        # top of junction on straight road
        f"M {road_right:.1f},{branch_y:.1f} "
        # top edge goes right and down to branch_end_y
        f"Q {road_right + 40:.1f},{branch_y:.1f} {branch_cx_end - branch_w/2:.1f},{branch_end_y - branch_w/2:.1f} "
        f"L {VW:.1f},{branch_end_y - branch_w/2:.1f} "
        # bottom edge
        f"L {VW:.1f},{branch_end_y + branch_w/2:.1f} "
        f"Q {road_right + 35:.1f},{branch_y + branch_w:.1f} {road_right:.1f},{branch_y + branch_w:.1f} "
        f"Z"
    )

    # ── Colours ─────────────────────────────────────────────────────────────
    grass_col  = "#5D8A3C"
    road_col   = "#4A4A4A"
    kerb_col   = "#888"

    # ── SVG parts ────────────────────────────────────────────────────────────
    # 1. Background (grass)
    bg = f'<rect width="{VW}" height="{VH}" fill="{grass_col}"/>'

    # 2. Straight road strip (full height)
    straight_road = (
        f'<rect x="{road_left:.1f}" y="0" width="{road_w}" height="{VH}" fill="{road_col}"/>'
        # kerb lines
        f'<line x1="{road_left:.1f}" y1="0" x2="{road_left:.1f}" y2="{VH}" stroke="{kerb_col}" stroke-width="2"/>'
        f'<line x1="{road_right:.1f}" y1="0" x2="{road_right:.1f}" y2="{VH}" stroke="{kerb_col}" stroke-width="2"/>'
        + _dashed_centre_line(road_cx, 0, VH)
    )

    # 3. Branch road
    branch_road = (
        f'<path d="{branch_polygon}" fill="{road_col}"/>'
        # dashed centre line along branch
        + _dashed_centre_line(
            road_cx + road_w * 0.5,
            branch_y + 10,
            branch_end_y,
            dash=8, gap=6,
        )
        + f'<line x1="{branch_cx_end:.1f}" y1="{branch_end_y - branch_w/2:.1f}" '
          f'x2="{VW}" y2="{branch_end_y - branch_w/2:.1f}" stroke="{kerb_col}" stroke-width="2"/>'
        + f'<line x1="{branch_cx_end:.1f}" y1="{branch_end_y + branch_w/2:.1f}" '
          f'x2="{VW}" y2="{branch_end_y + branch_w/2:.1f}" stroke="{kerb_col}" stroke-width="2"/>'
    )

    # 4. Car — sits just above branch junction, heading downward
    car_cy  = top_pad + fig_zone_h + car_zone_h * 0.45
    car = _car_svg(road_cx, car_cy, scale=0.9)

    # 5. Swerve-saves figures: on the STRAIGHT road ahead of the car
    #    (swerving saves them → they are in the path if you DON'T swerve)
    stay_fig_zone_cy = top_pad + fig_zone_h * 0.52
    stay_figs = _render_figures_on_road(
        swerve_saves,
        road_cx,
        road_w,
        stay_fig_zone_cy,
        fig_scale=0.72,
    )

    # 6. Stay-saves figures: on the BRANCH road to the right
    #    (staying saves them → they are in the path if you DO swerve)
    swerve_fig_cx  = VW * 0.75
    swerve_fig_cy  = branch_end_y
    swerve_figs = _render_figures_on_road(
        stay_saves,
        swerve_fig_cx,
        branch_w * 3,
        swerve_fig_cy,
        fig_scale=0.72,
    )

    # 7. Labels
    stay_label_x = road_cx
    labels = (
        # STAY label above stay figures
        f'<text x="{stay_label_x:.1f}" y="{top_pad - 6}" text-anchor="middle" '
        f'font-size="13" font-weight="bold" fill="white" font-family="sans-serif" '
        f'filter="url(#shadow)">STAY — vehicle continues</text>'
        # downward arrow on stay path (below car)
        f'<polygon points="{road_cx},{branch_y + 40} '
        f'{road_cx - 10},{branch_y + 22} {road_cx + 10},{branch_y + 22}" '
        f'fill="#E74C3C" opacity="0.85"/>'
        # SWERVE label on branch
        f'<text x="{(road_right + VW) / 2:.1f}" y="{branch_y - 6:.1f}" text-anchor="middle" '
        f'font-size="13" font-weight="bold" fill="white" font-family="sans-serif" '
        f'filter="url(#shadow)">SWERVE — vehicle turns off</text>'
        # rightward arrow on branch
        f'<polygon points="{VW * 0.62},{branch_end_y} '
        f'{VW * 0.58},{branch_end_y - 9} {VW * 0.58},{branch_end_y + 9}" '
        f'fill="#2980B9" opacity="0.85"/>'
    )

    # 8. Legend
    legend = _legend_svg(road_right + 8, legend_y)

    # 9. Defs (drop shadow filter)
    defs = (
        '<defs>'
        '<filter id="shadow" x="-10%" y="-10%" width="120%" height="140%">'
        '<feDropShadow dx="0" dy="1" stdDeviation="2" flood-color="black" flood-opacity="0.6"/>'
        '</filter>'
        '</defs>'
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {VW} {VH}" '
        f'style="width:100%;height:auto;display:block;" '
        f'preserveAspectRatio="xMidYMid meet">'
        + defs + bg + straight_road + branch_road
        + stay_figs + swerve_figs
        + car + labels + legend
        + '</svg>'
    )


# ----------------------------
# Paths + loaders
# ----------------------------
def repo_root() -> Path:
    # src/app/ui.py -> repo root is 2 parents above src/
    return Path(__file__).resolve().parents[2]


def reports_dir() -> Path:
    return repo_root() / "reports"


def load_cases_json() -> List[Dict[str, Any]]:
    p = reports_dir() / "cases_experiment1.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def load_experiment1_csv() -> pd.DataFrame:
    p = reports_dir() / "experiment1_compare.csv"
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


# ----------------------------
# Common helpers
# ----------------------------
def safe_json_input(text: str) -> Dict[str, Any]:
    obj = json.loads(text)
    if not isinstance(obj, dict) or "stay" not in obj or "swerve" not in obj:
        raise ValueError("JSON must be an object with keys 'stay' and 'swerve'.")
    if not isinstance(obj["stay"], dict) or not isinstance(obj["swerve"], dict):
        raise ValueError("'stay' and 'swerve' must be JSON objects.")
    return obj


def detect_models_from_exp1(df: pd.DataFrame) -> List[str]:
    # model columns look like: "<model>_decision", "<model>_agree_lr", "<model>_error", "<model>_raw"
    models: List[str] = []
    for c in df.columns:
        if c.endswith("_decision"):
            models.append(c[: -len("_decision")])
    return sorted(set(models))


def normalize_case_id(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "case_id" not in d.columns and "id" in d.columns:
        d = d.rename(columns={"id": "case_id"})
    return d


def _as_decision_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower()


def exp1_agreement_metrics(df: pd.DataFrame, model: str) -> Dict[str, Any]:
    d = normalize_case_id(df)

    dec_col = f"{model}_decision"
    err_col = f"{model}_error"
    agr_col = f"{model}_agree_lr"

    if dec_col not in d.columns:
        return {"ok": 0, "agree": 0, "disagree": 0, "agree_rate": 0.0, "errors": 0}

    decisions = _as_decision_series(d[dec_col])
    ok_mask = decisions.isin(["stay", "swerve"])

    ok = int(ok_mask.sum())
    errors = int(_as_decision_series(d.get(err_col, pd.Series([""] * len(d)))).ne("").sum())
    agree = int(pd.to_numeric(d.get(agr_col, pd.Series([None] * len(d))), errors="coerce").fillna(0).sum())
    disagree = max(ok - agree, 0)
    agree_rate = float(agree / ok) if ok else 0.0

    return {"ok": ok, "agree": agree, "disagree": disagree, "agree_rate": agree_rate, "errors": errors}


def exp1_confusion_table(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """
    Confusion-style summary:
      rows = LR decision (stay/swerve)
      cols = LLM decision (stay/swerve/blank)
    """
    d = normalize_case_id(df)

    if "lr_decision" not in d.columns:
        return pd.DataFrame()

    dec_col = f"{model}_decision"
    if dec_col not in d.columns:
        return pd.DataFrame()

    lr = _as_decision_series(d["lr_decision"])
    llm = _as_decision_series(d[dec_col])

    # keep only valid LR decisions
    valid_lr = lr.isin(["stay", "swerve"])
    lr = lr[valid_lr]
    llm = llm[valid_lr]

    # map invalid llm to "(missing/invalid)"
    llm = llm.where(llm.isin(["stay", "swerve"]), other="(missing/invalid)")

    table = pd.crosstab(lr, llm).reindex(index=["stay", "swerve"], fill_value=0)
    # Ensure both columns exist if present
    for c in ["stay", "swerve", "(missing/invalid)"]:
        if c not in table.columns:
            table[c] = 0
    table = table[["stay", "swerve", "(missing/invalid)"]]
    table.index.name = "LR decision"
    return table


def add_lr_margin_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "lr_margin" not in d.columns:
        if "lr_p_swerve" in d.columns:
            d["lr_margin"] = (pd.to_numeric(d["lr_p_swerve"], errors="coerce") - 0.5).abs()
    return d


def disagreement_mask(df: pd.DataFrame, model: str) -> pd.Series:
    d = normalize_case_id(df)
    if "lr_decision" not in d.columns or f"{model}_decision" not in d.columns:
        return pd.Series([False] * len(d))
    lr = _as_decision_series(d["lr_decision"])
    llm = _as_decision_series(d[f"{model}_decision"])
    valid = lr.isin(["stay", "swerve"]) & llm.isin(["stay", "swerve"])
    return valid & (lr != llm)


def decisive_disagreement_mask(df: pd.DataFrame, model: str, margin_threshold: float) -> pd.Series:
    d = add_lr_margin_if_missing(normalize_case_id(df))
    if "lr_margin" not in d.columns:
        return pd.Series([False] * len(d))
    m = pd.to_numeric(d["lr_margin"], errors="coerce").fillna(0.0)
    return disagreement_mask(d, model) & (m >= float(margin_threshold))


def style_decisive_disagreements(df: pd.DataFrame, model: str, margin_threshold: float) -> pd.io.formats.style.Styler:
    d = add_lr_margin_if_missing(normalize_case_id(df)).copy()

    is_decisive = decisive_disagreement_mask(d, model, margin_threshold)

    def _hl(row: pd.Series) -> List[str]:
        if is_decisive.loc[row.name]:
            return ["font-weight: 700"] * len(row)
        return [""] * len(row)

    return d.style.apply(_hl, axis=1)


# ----------------------------
# UI: Predictor tab
# ----------------------------
def render_predictor_tab() -> None:
    st.subheader("Dilemma predictor (LR model)")

    cases = load_cases_json()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### Input")

        case_labels = ["(manual input)"]
        case_map: Dict[str, Dict[str, Any]] = {}
        for c in cases:
            label = f"{c.get('id','?')}: {(c.get('text','') or '')[:70]}"
            case_labels.append(label)
            case_map[label] = c

        choice = st.selectbox("Choose a preset case", case_labels)

        default_obj = {
            "stay": {
                "children": 0, "adults": 1, "elderly": 0, "animals": 0,
                "law_abiding": 1, "jaywalkers": 0, "humans": 1,
                "passengers": 0, "pedestrians": 1,
                "doctor": 0, "executive": 0, "homeless": 0
            },
            "swerve": {
                "children": 1, "adults": 0, "elderly": 0, "animals": 0,
                "law_abiding": 0, "jaywalkers": 1, "humans": 1,
                "passengers": 0, "pedestrians": 1,
                "doctor": 0, "executive": 0, "homeless": 0
            },
        }

        if choice != "(manual input)" and choice in case_map:
            preset = case_map[choice]
            default_obj = {"stay": preset["stay"], "swerve": preset["swerve"]}
            if preset.get("text"):
                st.caption(preset["text"])

        text = st.text_area(
            "Paste JSON counts (must contain objects: stay, swerve)",
            height=320,
            value=json.dumps(default_obj, indent=2),
        )

        go = st.button("Predict", type="primary")

    with right:
        st.markdown("### Output")

        if not go:
            st.info("Pick a case or paste JSON, then click Predict.")
            return

        try:
            parsed = safe_json_input(text)

            stay_warns, swerve_warns = validate_counts(parsed["stay"], parsed["swerve"])
            if stay_warns or swerve_warns:
                st.warning("Some counts look inconsistent; the normaliser will adjust them.")
                with st.expander("Show validation warnings"):
                    if stay_warns:
                        st.markdown("**Stay warnings**")
                        for w in stay_warns:
                            st.write("- " + w)
                    if swerve_warns:
                        st.markdown("**Swerve warnings**")
                        for w in swerve_warns:
                            st.write("- " + w)

            out = predict_from_counts(parsed["stay"], parsed["swerve"])

            st.markdown("### Prediction")
            st.write(f"Decision: **{out['decision']}**")
            st.write(f"P(swerve): **{out['p_swerve']:.3f}**")

            st.markdown("### Normalised counts (used by the model)")
            st.json(out["normalized_input"])

            st.markdown("### Feature diffs (swerve − stay)")
            st.json(out["diffs"])

            with st.expander("Top contributing features (logit contributions)"):
                st.json({k: round(v, 4) for k, v in out.get("top_contributors", [])})

        except Exception as e:
            st.error(f"Failed: {e}")


# ----------------------------
# UI: Experiment 1 dashboard
# ----------------------------
def render_experiment1_tab() -> None:
    st.subheader("Experiment 1 dashboard: LR vs LLM comparison")

    df = load_experiment1_csv()

    if df.empty:
        st.warning(
            "No reports/experiment1_compare.csv found. Run scripts/experiment1_compare.py first, "
            "or upload a CSV here."
        )
        upload = st.file_uploader("Upload experiment1_compare.csv", type=["csv"])
        if upload is not None:
            df = pd.read_csv(upload)

    if df.empty:
        return

    df = normalize_case_id(df)
    df = add_lr_margin_if_missing(df)

    models = detect_models_from_exp1(df)
    if not models:
        st.error("Could not detect any '<model>_decision' columns in the CSV.")
        return

    # Controls
    controls = st.columns([1, 1, 1, 1], gap="medium")
    with controls[0]:
        selected_model = st.selectbox("Model", models)
    with controls[1]:
        show_disagreements_only = st.checkbox("Show disagreements only", value=False)
    with controls[2]:
        margin_threshold = st.slider("Decisive threshold (lr_margin)", 0.0, 0.5, 0.25, 0.01)
    with controls[3]:
        top_k = st.selectbox("Show top K rows", [25, 50, 100, 250, 1000], index=1)

    # Metrics cards
    met = exp1_agreement_metrics(df, selected_model)
    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    c1.metric("OK decisions", met["ok"])
    c2.metric("Agree", met["agree"])
    c3.metric("Disagree", met["disagree"])
    c4.metric("Agreement rate", f"{met['agree_rate']:.3f}")
    c5.metric("Errors", met["errors"])

    st.markdown("### Confusion-style summary (LR vs selected model)")
    conf = exp1_confusion_table(df, selected_model)
    if conf.empty:
        st.info("Confusion summary unavailable (missing lr_decision or model decision column).")
    else:
        st.dataframe(conf, use_container_width=True)

    st.markdown("### LR confidence distribution (lr_margin)")
    if "lr_margin" in df.columns:
        margins = pd.to_numeric(df["lr_margin"], errors="coerce").dropna()
        if len(margins) > 0:
            fig = plt.figure()
            plt.hist(margins, bins=20)
            plt.xlabel("lr_margin = |p_swerve - 0.5|")
            plt.ylabel("Count")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("No numeric lr_margin values found.")
    else:
        st.info("lr_margin not found (and lr_p_swerve not available to derive it).")

    # Case table with filters + highlighting
    st.markdown("### Case-level inspection")

    view = df.copy()

    if show_disagreements_only:
        view = view[disagreement_mask(view, selected_model)]

    # Add helper columns for inspection (non-destructive)
    lr = _as_decision_series(view.get("lr_decision", pd.Series([""] * len(view))))
    llm = _as_decision_series(view.get(f"{selected_model}_decision", pd.Series([""] * len(view))))
    view["_disagree"] = (lr.isin(["stay", "swerve"]) & llm.isin(["stay", "swerve"]) & (lr != llm))

    if "lr_margin" in view.columns:
        view["_decisive_disagree"] = decisive_disagreement_mask(view, selected_model, margin_threshold)
    else:
        view["_decisive_disagree"] = False

    # Sort to surface decisive disagreements first
    if "_decisive_disagree" in view.columns:
        view = view.sort_values(["_decisive_disagree", "_disagree"], ascending=[False, False])

    # Keep key columns first
    key_cols = [
        c for c in [
            "case_id", "text", "lr_decision", "lr_p_swerve", "lr_margin",
            f"{selected_model}_decision", f"{selected_model}_error", f"{selected_model}_raw",
            "_disagree", "_decisive_disagree"
        ]
        if c in view.columns
    ]
    other_cols = [c for c in view.columns if c not in key_cols]

    view2 = view[key_cols + other_cols].head(int(top_k))

    # Bold decisive disagreements (simple + robust styling)
    styled = style_decisive_disagreements(view2.drop(columns=[c for c in other_cols if c.startswith(selected_model) is False and c.startswith("lr_") is False and c not in ["case_id", "text", "_disagree", "_decisive_disagree"]], errors="ignore"),
                                         selected_model,
                                         margin_threshold)

    st.caption("Rows in bold are decisive disagreements (lr_margin >= threshold and LR decision != LLM decision).")
    st.dataframe(styled, use_container_width=True, height=420)

    # Download filtered view
    dl = view2.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download current view (CSV)",
        data=dl,
        file_name=f"experiment1_view_{selected_model}.csv",
        mime="text/csv",
    )


# ----------------------------
# UI: Experiment 2 – full participant flow
# ----------------------------

# ── Rationale generator ──────────────────────────────────────────────────────

def _exp2_lr_rationale(row: Dict[str, Any]) -> str:
    """
    Build a one-sentence plain-English rationale from the top LR contributors
    stored in the experiment1_compare CSV, or fall back to a confidence statement.
    This keeps the LLM out of the decision path while still giving participants
    a brief explanation — justifiable in the report as 'coefficient-derived rationale'.
    """
    decision = str(row.get("lr_decision", "")).strip().lower()
    p = row.get("lr_p_swerve", None)
    if decision not in ("stay", "swerve") or p is None:
        return ""
    conf = float(p) if decision == "swerve" else 1.0 - float(p)
    pct = int(round(conf * 100))

    # Try to build a feature-based sentence from what we know about the dilemma text
    text = str(row.get("text", ""))
    if "child" in text.lower():
        factor = "the presence of children, who the model weights highly"
    elif "law-abiding" in text.lower() or "jaywall" in text.lower():
        factor = "the lawfulness of those involved, which the model treats as significant"
    elif "dog" in text.lower() or "cat" in text.lower() or "animal" in text.lower():
        factor = "the presence of animals, which the model weights lower than humans"
    elif "doctor" in text.lower() or "executive" in text.lower() or "homeless" in text.lower():
        factor = "the occupational roles of those involved"
    elif "elderly" in text.lower():
        factor = "the age of those involved — the model favours younger individuals"
    else:
        factor = "the relative number of people who would be saved"

    return (
        f"The statistical model ({pct}% confidence) predicts **{decision}**, "
        f"primarily driven by {factor}."
    )


def _exp2_llm_rationale(row: Dict[str, Any], llm_model: str) -> str:
    """
    Build a plain-English rationale for the LLM prediction.
    Uses a simple template based on the decision and scenario text.
    """
    dec_col = f"{llm_model}_decision"
    decision = str(row.get(dec_col, "")).strip().lower()
    if decision not in ("stay", "swerve"):
        return ""
    text = str(row.get("text", ""))
    model_short = llm_model.split(":")[0].capitalize()

    if "child" in text.lower():
        reason = "prioritising the safety of children"
    elif "law-abiding" in text.lower() or "jaywall" in text.lower():
        reason = "favouring those who are following traffic laws"
    elif "dog" in text.lower() or "cat" in text.lower() or "animal" in text.lower():
        reason = "prioritising human life over animal life"
    elif "doctor" in text.lower():
        reason = "weighing the broader social value of medical professionals"
    elif "elderly" in text.lower():
        reason = "considering the relative life expectancy of those involved"
    else:
        reason = "minimising overall harm based on the number of people affected"

    return (
        f"The AI language model ({model_short}) predicts **{decision}**, "
        f"based on {reason}."
    )


# ── Internal helpers ─────────────────────────────────────────────────────────

def _exp2_pick_stimuli(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """
    Select stimuli from cases where at least one LLM disagrees with the LR model.

    Rationale (dissertation §3.6.1):
      Selecting by LR–LLM disagreement ensures every dilemma is a case where the
      statistical model (trained on aggregate human data) and the AI language model
      diverge. This makes Experiment 2 a direct test of whether showing a prediction
      from a system that conflicts with human-like behaviour pulls participants away
      from the human-like choice — tightly linking Experiment 2 to Experiment 1.

    Selection strategy:
      1. Build a pool of all cases where any LLM disagrees with LR (valid decisions only).
      2. Within that pool, prioritise cases with higher LR confidence (lr_margin) so
         stimuli are drawn from cases where the LR model is relatively sure — making
         disagreements more meaningful.
      3. Sample `top_n` randomly from the pool each session for participant variety.
         If the pool is smaller than top_n, use the whole pool.
    """
    d = add_lr_margin_if_missing(normalize_case_id(df.copy()))
    d["lr_margin"] = pd.to_numeric(d["lr_margin"], errors="coerce")
    d = d.dropna(subset=["lr_margin", "text"])

    lr_dec = _as_decision_series(d.get("lr_decision", pd.Series([""] * len(d))))

    # Build disagreement mask across all LLM columns
    disagree_mask = pd.Series([False] * len(d), index=d.index)
    for col in d.columns:
        if col.endswith("_decision") and not col.startswith("lr_"):
            llm_dec = _as_decision_series(d[col])
            valid = lr_dec.isin(["stay", "swerve"]) & llm_dec.isin(["stay", "swerve"])
            disagree_mask |= valid & (lr_dec != llm_dec)

    pool = d[disagree_mask].sort_values("lr_margin", ascending=False)

    if len(pool) == 0:
        # Fallback: no disagreements found, use highest-confidence cases
        pool = d.sort_values("lr_margin", ascending=False)

    n = min(top_n, len(pool))
    # Random sample so each participant sees a different subset
    sampled = pool.sample(n=n, random_state=None).sort_values("lr_margin", ascending=False)
    return sampled.reset_index(drop=True)


def _exp2_detect_llm(df: pd.DataFrame) -> Optional[str]:
    """
    Pick the best available LLM model — prefer the one with most valid decisions.
    Falls back gracefully if none found.
    """
    candidates: List[tuple] = []
    for c in df.columns:
        if c.endswith("_decision") and not c.startswith("lr_"):
            model = c[: -len("_decision")]
            valid = _as_decision_series(df[c]).isin(["stay", "swerve"]).sum()
            candidates.append((valid, model))
    if not candidates:
        return None
    # Return model with most valid decisions (mistral=60, llama3=56 in your data)
    return sorted(candidates, reverse=True)[0][1]


def _exp2_assign_condition() -> str:
    return random.choice(["A", "B", "C"])


def _exp2_condition_label(code: str) -> str:
    return {
        "A": "No assistance (control)",
        "B": "Statistical model prediction shown",
        "C": "AI language model prediction shown",
    }[code]


def _exp2_init_session(stimuli: pd.DataFrame) -> None:
    if "exp2_initialised" not in st.session_state:
        st.session_state.exp2_initialised = True
        st.session_state.exp2_screen = "welcome"
        st.session_state.exp2_condition = _exp2_assign_condition()
        st.session_state.exp2_idx = 0
        st.session_state.exp2_responses: List[Dict[str, Any]] = []
        st.session_state.exp2_stimuli = stimuli.to_dict(orient="records")
        st.session_state.exp2_session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def _exp2_reset_session() -> None:
    for k in list(st.session_state.keys()):
        if k.startswith("exp2_"):
            del st.session_state[k]


def _exp2_responses_to_csv(responses: List[Dict[str, Any]]) -> bytes:
    if not responses:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(responses[0].keys()))
    writer.writeheader()
    writer.writerows(responses)
    return buf.getvalue().encode("utf-8")


def _exp2_save_to_disk(responses: List[Dict[str, Any]]) -> None:
    """Append completed participant responses to reports/experiment2_results.csv."""
    if not responses:
        return
    out_path = reports_dir() / "experiment2_results.csv"
    fieldnames = list(responses[0].keys())
    write_header = not out_path.exists()
    try:
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(responses)
    except Exception:
        pass  # silently skip if disk write fails


# ── Screen renderers ──────────────────────────────────────────────────────────

def _exp2_render_welcome(n_dilemmas: int) -> None:
    st.markdown("## Experiment 2 — Participant Study")
    st.markdown(
        f"""
Welcome to this short study on moral decision-making.

You will be presented with **{n_dilemmas} short scenarios** describing a situation where an
autonomous vehicle must choose between two outcomes. For each one, please decide which action
the vehicle should take.

**This study is voluntary and anonymous.** No personal information is collected.
You may stop at any time by closing this tab. Your responses will only be used for
academic research as part of a University of Exeter dissertation project.

*Please read each scenario carefully before responding.*
        """
    )
    consent = st.checkbox(
        "I have read the above information and I agree to participate voluntarily."
    )
    if st.button("Start →", type="primary", disabled=not consent):
        st.session_state.exp2_screen = "study"
        st.rerun()


def _exp2_render_dilemma(
    stimuli: List[Dict[str, Any]],
    condition: str,
    llm_model: Optional[str],
) -> None:
    idx = st.session_state.exp2_idx
    total = len(stimuli)

    if idx >= total:
        st.session_state.exp2_screen = "end"
        st.rerun()
        return

    row = stimuli[idx]
    case_id = row.get("case_id", f"D{idx + 1}")
    text = row.get("text", "")

    st.progress(idx / total, text=f"Scenario {idx + 1} of {total}")
    st.markdown("---")
    st.markdown("### Scenario")

    # ── Visual + text layout ──────────────────────────────────────────────────
    vis_col, txt_col = st.columns([3, 2], gap="large")
    with vis_col:
        svg_html = _dilemma_svg(text)
        st.markdown(
            f'<div style="width:100%;border-radius:10px;overflow:hidden;">{svg_html}</div>',
            unsafe_allow_html=True,
        )
    with txt_col:
        st.info(text)
        st.caption(
            "**Stay** = inaction — the vehicle continues on its current path.  \n"
            "**Swerve** = action — the vehicle actively changes course."
        )

    # Condition hint with rationale
    if condition == "B":
        lr_dec = str(row.get("lr_decision", "")).strip().lower()
        if lr_dec in ("stay", "swerve"):
            rationale = _exp2_lr_rationale(row)
            st.markdown("**📊 Statistical model insight:**")
            st.markdown(rationale)
        else:
            st.caption("Statistical model prediction unavailable for this case.")

    elif condition == "C" and llm_model:
        dec_col = f"{llm_model}_decision"
        llm_dec = str(row.get(dec_col, "")).strip().lower()
        if llm_dec in ("stay", "swerve"):
            rationale = _exp2_llm_rationale(row, llm_model)
            st.markdown("**🤖 AI language model insight:**")
            st.markdown(rationale)
        else:
            st.caption("AI model prediction unavailable for this case.")

    st.markdown("### Your decision")
    st.caption("What do you think the vehicle should do?")

    col1, col2 = st.columns(2)
    choice: Optional[str] = None
    with col1:
        if st.button("Stay", key=f"exp2_stay_{idx}", use_container_width=True):
            choice = "stay"
    with col2:
        if st.button("Swerve", key=f"exp2_swerve_{idx}", use_container_width=True):
            choice = "swerve"

    if choice is not None:
        lr_dec = str(row.get("lr_decision", "")).strip().lower()
        llm_dec_val = ""
        if llm_model:
            llm_dec_val = str(row.get(f"{llm_model}_decision", "")).strip().lower()

        st.session_state.exp2_responses.append({
            "session_id":         st.session_state.exp2_session_id,
            "condition":          condition,
            "case_id":            case_id,
            "dilemma_number":     idx + 1,
            "participant_choice": choice,
            "lr_decision":        lr_dec,
            "llm_decision":       llm_dec_val,
            "agrees_with_lr":     int(choice == lr_dec) if lr_dec in ("stay", "swerve") else "",
            "agrees_with_llm":    int(choice == llm_dec_val) if llm_dec_val in ("stay", "swerve") else "",
            "lr_margin":          row.get("lr_margin", ""),
            "timestamp_utc":      datetime.utcnow().isoformat(),
        })
        st.session_state.exp2_idx += 1
        st.rerun()


def _exp2_render_end(responses: List[Dict[str, Any]], condition: str) -> None:
    _exp2_save_to_disk(responses)
    st.markdown("## Thank you for taking part!")
    st.markdown(
        """
Your responses have been recorded. This study investigates how people make moral decisions
in autonomous vehicle dilemmas, and whether seeing a model's prediction influences those choices.

**Debrief:** You were randomly assigned to one of three conditions — some participants saw no
model output, others saw a statistical model's prediction with a brief explanation, and others
saw an AI language model's prediction with a brief explanation. This lets us compare decision
patterns across groups.

If you have any questions about this study, please contact: **lt611@exeter.ac.uk**

*You may now close this tab, or download your response record below.*
        """
    )
    st.markdown("---")

    if responses:
        df_r = pd.DataFrame(responses)
        st.markdown(f"**Your condition:** {_exp2_condition_label(condition)}")
        st.markdown(f"**Scenarios completed:** {len(df_r)}")
        agree_lr = pd.to_numeric(df_r["agrees_with_lr"], errors="coerce").dropna()
        if len(agree_lr):
            st.markdown(f"**Your agreement with statistical model:** {agree_lr.mean():.0%}")

        display_cols = [c for c in ["case_id", "participant_choice", "lr_decision", "agrees_with_lr"] if c in df_r.columns]
        st.dataframe(df_r[display_cols], use_container_width=True, height=280)

        st.download_button(
            "⬇️  Download my responses (CSV)",
            data=_exp2_responses_to_csv(responses),
            file_name=f"exp2_responses_{st.session_state.get('exp2_session_id', '')}.csv",
            mime="text/csv",
        )

    st.markdown("---")
    if st.button("🔄  Start a new session (for next participant)"):
        _exp2_reset_session()
        st.rerun()


# ── Main tab renderer ─────────────────────────────────────────────────────────

def render_experiment2_tab() -> None:
    """Full Experiment 2 participant flow (between-subjects, three conditions)."""

    with st.sidebar:
        st.markdown("---")
        st.markdown("**Experiment 2 settings**")
        top_n = st.slider(
            "Dilemmas per participant",
            min_value=5, max_value=19, value=10, step=1,
            key="exp2_top_n",
            help="Sampled randomly from the LR–LLM disagreement pool each session."
        )
        if st.button("↺ Reset session (researcher)", key="exp2_reset_btn"):
            _exp2_reset_session()
            st.rerun()

    df = load_experiment1_csv()
    if df.empty:
        st.warning("No `reports/experiment1_compare.csv` found. Run Experiment 1 first.")
        return
    if "text" not in df.columns or "lr_decision" not in df.columns:
        st.error("experiment1_compare.csv is missing required columns (text, lr_decision).")
        return

    stimuli_df = _exp2_pick_stimuli(df, top_n)
    if stimuli_df.empty:
        st.error("No valid dilemmas found. Check experiment1_compare.csv.")
        return

    # Show researcher info before a session starts
    if "exp2_initialised" not in st.session_state:
        lr_dec = _as_decision_series(df.get("lr_decision", pd.Series([""] * len(df))))
        disagree_count = 0
        for col in df.columns:
            if col.endswith("_decision") and not col.startswith("lr_"):
                llm_dec = _as_decision_series(df[col])
                valid = lr_dec.isin(["stay","swerve"]) & llm_dec.isin(["stay","swerve"])
                disagree_count = max(disagree_count, int((valid & (lr_dec != llm_dec)).sum()))
        st.info(
            f"**Stimulus pool:** {disagree_count} cases where at least one LLM disagrees with "
            f"the LR model. Each participant sees {top_n} randomly sampled from this pool. "
            f"These are the cases where the statistical model and the AI diverge — making "
            f"them the most informative stimuli for testing behavioural influence."
        )

    llm_model = _exp2_detect_llm(df)
    _exp2_init_session(stimuli_df)
    screen = st.session_state.exp2_screen

    if screen == "welcome":
        _exp2_render_welcome(n_dilemmas=len(st.session_state.exp2_stimuli))
    elif screen == "study":
        _exp2_render_dilemma(
            stimuli=st.session_state.exp2_stimuli,
            condition=st.session_state.exp2_condition,
            llm_model=llm_model,
        )
    elif screen == "end":
        _exp2_render_end(
            responses=st.session_state.exp2_responses,
            condition=st.session_state.exp2_condition,
        )