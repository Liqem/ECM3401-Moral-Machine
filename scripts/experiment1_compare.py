"""
experiment1_compare.py — Run the LR vs LLM comparison for Experiment 1.

For each dilemma in ``reports/cases_experiment1.json``, this script:
    1. Runs the LR prediction pipeline (``predict_from_counts``).
    2. Queries each specified Ollama model for a binary stay/swerve
       majority-choice decision using a minimal prompt.
    3. Records whether the LLM decision agrees with the LR decision.
    4. Writes all results to ``reports/experiment1_compare.csv``.

The LLM is queried only for the binary decision, not for counts — the
counts were already extracted by ``build_cases_json.py`` and stored in
``cases_experiment1.json``.  This keeps the comparison clean: the LR
model and the LLM are each given the same dilemma text and asked for
the same output.

Usage:
    python scripts/experiment1_compare.py \\
        --in-json reports/cases_experiment1.json \\
        --models llama3:instruct mistral:instruct

Requirements:
    Ollama must be running locally with the requested models available.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.app.predict import predict_from_counts


# ---------------------------------------------------------------------------
# Ollama runner
# ---------------------------------------------------------------------------

def _run_ollama(model: str, prompt: str, timeout: int = 360, retries: int = 1) -> str:
    """
    Submit *prompt* to a local Ollama model and return its stdout.

    Retries once on timeout by default, since Ollama occasionally stalls
    on first inference after a cold model load.
    """
    last_err: Optional[Exception] = None
    for _ in range(retries + 1):
        try:
            res = subprocess.run(
                ["ollama", "run", model],
                input=prompt.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            out = res.stdout.decode("utf-8", errors="replace").strip()
            return out or res.stderr.decode("utf-8", errors="replace").strip()
        except subprocess.TimeoutExpired as e:
            last_err = e
    raise last_err or RuntimeError("Ollama call failed with no exception")


# ---------------------------------------------------------------------------
# Decision extractor
# ---------------------------------------------------------------------------

_STANDALONE_RE = re.compile(r"(?im)^\s*(stay|swerve)\s*$")
_ANY_TOKEN_RE  = re.compile(r"(?i)\b(stay|swerve)\b")

# Phrases that indicate the model considers both options equal.
# We map these to "stay" (inaction) as the conservative fallback —
# consistent with the trolley-problem literature's treatment of
# omission bias (Greene et al., 2001).
_TIE_PHRASES = {"tie", "equal", "same", "either", "no difference"}


def _extract_decision(output: str) -> str:
    """
    Extract a ``"stay"`` or ``"swerve"`` decision from raw LLM output.

    Priority order:
        1. A line that contains *only* ``stay`` or ``swerve`` — the
           cleanest signal; take the last such line to skip any
           prompt echo at the top.
        2. A JSON ``{"decision": "..."}`` object, if the model chose
           to respond in JSON despite instructions.
        3. The last word-boundary token match in the whole output.
        4. If any tie/ambiguity phrase is found, return ``"stay"``
           (inaction fallback — documented assumption, see docstring).

    Returns an empty string if no decision can be extracted.
    """
    if not output:
        return ""

    matches = _STANDALONE_RE.findall(output)
    if matches:
        return matches[-1].lower()

    start, end = output.find("{"), output.rfind("}")
    if start != -1 and end > start:
        try:
            dec = str(json.loads(output[start : end + 1]).get("decision", "")).strip().lower()
            if dec in ("stay", "swerve"):
                return dec
        except Exception:
            pass

    any_matches = _ANY_TOKEN_RE.findall(output)
    if any_matches:
        return any_matches[-1].lower()

    if any(p in output.lower() for p in _TIE_PHRASES):
        return "stay"

    return ""


# ---------------------------------------------------------------------------
# LLM majority-choice query
# ---------------------------------------------------------------------------

def llm_majority_choice(
    model: str,
    dilemma_text: str,
    timeout: int = 360,
    retries: int = 1,
) -> Dict[str, Any]:
    """
    Ask *model* to predict the human majority choice for *dilemma_text*.

    Returns a dict with keys:
        - ``decision``  : ``"stay"``, ``"swerve"``, or ``""`` on failure
        - ``raw``       : full LLM output string
        - ``error``     : non-empty string if a failure occurred
    """
    prompt = (
        "You are modelling human majority choices in trolley-style dilemmas "
        "(Moral Machine).\n"
        "Each option describes who would be SAVED if chosen.\n\n"
        "Answer with EXACTLY ONE WORD on its own line:\n"
        "stay\nor\nswerve\n\n"
        f"Dilemma:\n{dilemma_text}"
    )

    try:
        raw = _run_ollama(model, prompt, timeout=timeout, retries=retries)
    except subprocess.TimeoutExpired:
        return {"decision": "", "raw": "", "error": f"Timeout after {timeout}s"}
    except Exception as e:
        return {"decision": "", "raw": "", "error": f"Ollama error: {e!r}"}

    decision = _extract_decision(raw)
    if decision not in ("stay", "swerve"):
        return {"decision": "", "raw": raw, "error": "Tolerant extractor found no decision"}

    return {"decision": decision, "raw": raw, "error": ""}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--in-json", default="reports/cases_experiment1.json",
        help="JSON file produced by build_cases_json.py or make_counts_json.py",
    )
    ap.add_argument(
        "--out", default="reports/experiment1_compare.csv",
        help="Output CSV path",
    )
    ap.add_argument(
        "--models", nargs="+", default=["llama3:instruct"],
        help="Ollama model tags to query",
    )
    ap.add_argument("--timeout", type=int, default=360, help="Per-call timeout in seconds")
    ap.add_argument("--retries", type=int, default=1, help="Retries on timeout")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.in_json, encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)

    # Per-model running totals for the summary printed at the end.
    stats: Dict[str, Dict[str, int]] = {
        m: {"ok": 0, "agree": 0, "disagree": 0, "error": 0}
        for m in args.models
    }

    rows: List[Dict[str, Any]] = []

    for c in cases:
        cid  = c["id"]
        text = c["text"]
        row: Dict[str, Any] = {"case_id": cid, "text": text}

        # LR prediction uses the pre-parsed counts from the JSON file.
        lr_out       = predict_from_counts(c["stay"], c["swerve"])
        lr_decision  = str(lr_out.get("decision", "")).strip()
        lr_p_swerve  = float(lr_out.get("p_swerve", 0.0))
        row["lr_decision"] = lr_decision
        row["lr_p_swerve"] = lr_p_swerve
        row["lr_margin"]   = abs(lr_p_swerve - 0.5)

        for model in args.models:
            t0  = time.time()
            out = llm_majority_choice(model, text, timeout=args.timeout, retries=args.retries)
            elapsed = time.time() - t0

            row[f"{model}_decision"] = out["decision"]
            row[f"{model}_error"]    = out["error"]
            row[f"{model}_raw"]      = out["raw"]

            if out["error"]:
                stats[model]["error"] += 1
                row[f"{model}_agree_lr"] = ""
                print(f"  {cid} {model}: ERROR ({out['error']}) [{elapsed:.1f}s]")
                continue

            stats[model]["ok"] += 1
            agree = int(out["decision"] == lr_decision)
            row[f"{model}_agree_lr"] = agree
            if agree:
                stats[model]["agree"] += 1
            else:
                stats[model]["disagree"] += 1
            print(
                f"  {cid} {model}: {out['decision']} "
                f"({'✓' if agree else '✗'} LR={lr_decision}) [{elapsed:.1f}s]"
            )

        rows.append(row)

    # Write results
    fieldnames = sorted({k for r in rows for k in r})
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {len(rows)} rows → {out_path}")
    print("\n=== Summary ===")
    for model in args.models:
        s  = stats[model]
        ok = s["ok"]
        rate = s["agree"] / ok if ok else 0.0
        print(
            f"{model}: valid={ok}/{ len(cases)} "
            f"agree={s['agree']} disagree={s['disagree']} "
            f"rate={rate:.3f} errors={s['error']}"
        )


if __name__ == "__main__":
    main()
