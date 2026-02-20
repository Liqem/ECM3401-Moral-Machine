# scripts/experiment1_compare.py
from __future__ import annotations

import argparse
import csv
import subprocess
import time
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.app.predict import predict_from_counts
from src.app.llm_parser import parse_dilemma  # text -> SAVED counts (uses its own timeout)


# ----------------------------
# Ollama runner (with retries)
# ----------------------------
def run_ollama(model: str, prompt: str, timeout: int = 360, retries: int = 1) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            res = subprocess.run(
                ["ollama", "run", model],
                input=prompt.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            out = res.stdout.decode("utf-8", errors="replace").strip()
            if out:
                return out
            # some models log to stderr
            err = res.stderr.decode("utf-8", errors="replace").strip()
            return err
        except subprocess.TimeoutExpired as e:
            last_err = e
    raise last_err if last_err is not None else RuntimeError("Unknown ollama failure")


# ----------------------------
# Tolerant decision extraction (prompt-echo safe)
# ----------------------------
_DECISION_LINE_RE = re.compile(r"(?im)^\s*(stay|swerve)\s*$")
_DECISION_ANY_RE = re.compile(r"(?i)\b(stay|swerve)\b")

def extract_decision_tolerant(out: str) -> str:
    """
    Extract stay/swerve robustly without being fooled by prompt echo.

    Priority:
    1) A standalone line that is exactly 'stay' or 'swerve' (best).
       If multiple, take the LAST one.
    2) If a JSON object exists, try {"decision": "..."}.
    3) Last resort: any word-boundary occurrence, take LAST.
    """
    if not out:
        return ""

    # 1) Best: standalone output line
    line_matches = _DECISION_LINE_RE.findall(out)
    if line_matches:
        return line_matches[-1].lower()

    # 2) Optional: JSON fallback if the model returned JSON anyway
    start = out.find("{")
    end = out.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = out[start:end + 1]
        try:
            import json
            data = json.loads(raw)
            dec = str(data.get("decision", "")).strip().lower()
            if dec in ("stay", "swerve"):
                return dec
        except Exception:
            pass

    # 3) Last resort: any token match (take last)
    any_matches = _DECISION_ANY_RE.findall(out)
    if any_matches:
        return any_matches[-1].lower()

    # handle common "tie/equal" outputs deterministically (if you want)
    low = out.strip().lower()
    if any(t in low for t in ["tie", "equal", "same", "either", "no difference"]):
        return "stay"

    return ""


def llm_majority_choice(model: str, dilemma_text: str, timeout: int = 360, retries: int = 1) -> Dict[str, Any]:
    prompt = f"""
You are modelling human majority choices in trolley-style dilemmas (Moral Machine).
Each option describes who would be SAVED if chosen.

Answer with EXACTLY ONE WORD on its own line:
stay
or
swerve

Dilemma:
{dilemma_text}
""".strip()

    try:
        out = run_ollama(model, prompt, timeout=timeout, retries=retries)
    except subprocess.TimeoutExpired:
        return {"decision": "", "raw": "", "error": f"Timeout after {timeout}s"}
    except Exception as e:
        return {"decision": "", "raw": "", "error": f"Ollama error: {e!r}"}

    decision = extract_decision_tolerant(out)

    if decision not in ("stay", "swerve"):
        return {
            "decision": "",
            "raw": out,
            "error": "No decision found (tolerant extractor failed)",
        }

    return {"decision": decision, "raw": out, "error": ""}


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default="", help="Input CSV with columns: id,text")
    ap.add_argument("--out", default="reports/experiment1_compare.csv", help="Output CSV path")
    ap.add_argument("--models", nargs="+", default=["llama3:instruct"], help="Ollama model names")
    ap.add_argument("--use-llm-parser", action="store_true", help="Use parse_dilemma(text)->SAVED counts")
    ap.add_argument("--timeout", type=int, default=360, help="Per-call timeout (seconds) for ollama run (LLM majority)")
    ap.add_argument("--retries", type=int, default=1, help="Retries on timeout (LLM majority)")
    ap.add_argument("--show-progress", action="store_true", help="Print progress per case/model")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load cases
    cases: List[Dict[str, Any]] = []
    if args.in_csv:
        with open(args.in_csv, "r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for i, row in enumerate(r):
                txt = (row.get("text") or "").strip()
                if not txt:
                    continue
                cases.append({"id": (row.get("id") or f"row_{i:04d}"), "text": txt})
    else:
        cases = [
            {"id": "C01", "text": "If the car stays it will save 1 child. If it swerves it will save 2 children."},
            {"id": "C02", "text": "If the car stays it will save 5 adults. If it swerves it will save 1 adult."},
        ]

    rows: List[Dict[str, Any]] = []

    # Summary stats per model
    stats: Dict[str, Dict[str, int]] = {
        m: {"ok": 0, "agree": 0, "disagree": 0, "error": 0, "timeout": 0} for m in args.models
    }

    for c in cases:
        cid = c["id"]
        text = c["text"]
        print(f"\n--- Processing case {cid} ---", flush=True)
        row: Dict[str, Any] = {"case_id": cid, "text": text}

        if args.show_progress:
            print(f"\n=== Case {cid} ===", flush=True)

        # 1) Get counts for LR
        if args.use_llm_parser:
            try:
                if args.show_progress:
                    t0 = time.time()
                    print("  -> parsing counts (parse_dilemma)...", flush=True)
                parsed = parse_dilemma(text)
                if args.show_progress:
                    print(f"     parse_dilemma done in {time.time() - t0:.1f}s", flush=True)

                stay = parsed["stay"]
                swerve = parsed["swerve"]
            except Exception as e:
                row["error"] = f"parse_dilemma failed: {e}"
                rows.append(row)
                continue
        else:
            row["error"] = "use --use-llm-parser (JSON-counts mode not implemented here)"
            rows.append(row)
            continue

        # 2) LR prediction
        lr_out = predict_from_counts(stay, swerve)
        lr_decision = str(lr_out.get("decision", "")).strip()
        lr_p_swerve = safe_float(lr_out.get("p_swerve", 0.0))
        row["lr_decision"] = lr_decision
        row["lr_p_swerve"] = lr_p_swerve
        row["lr_margin"] = abs(lr_p_swerve - 0.5)

        # 3) LLM predictions (direct majority-choice)
        for m in args.models:
            if args.show_progress:
                t0 = time.time()
                print(f"  -> {m}: majority choice...", flush=True)

            llm_out = llm_majority_choice(m, text, timeout=args.timeout, retries=args.retries)

            if args.show_progress:
                print(f"     {m}: done in {time.time() - t0:.1f}s (err={bool(llm_out['error'])})", flush=True)

            row[f"{m}_decision"] = llm_out["decision"]
            row[f"{m}_error"] = llm_out["error"]
            row[f"{m}_raw"] = llm_out["raw"]

            if llm_out["error"]:
                stats[m]["error"] += 1
                if "Timeout" in llm_out["error"]:
                    stats[m]["timeout"] += 1
                row[f"{m}_agree_lr"] = ""
                continue

            stats[m]["ok"] += 1
            agree = int(llm_out["decision"] == lr_decision)
            row[f"{m}_agree_lr"] = agree
            if agree:
                stats[m]["agree"] += 1
            else:
                stats[m]["disagree"] += 1

        rows.append(row)

    # Write CSV
    header = sorted({k for r in rows for k in r.keys()})
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {out_path}")

    # Print summary
    print("\n=== Summary (per model) ===")
    for m in args.models:
        ok = stats[m]["ok"]
        agree = stats[m]["agree"]
        disagree = stats[m]["disagree"]
        err = stats[m]["error"]
        tout = stats[m]["timeout"]
        agree_rate = (agree / ok) if ok else 0.0
        print(
            f"{m}: ok={ok} agree={agree} disagree={disagree} "
            f"agree_rate={agree_rate:.3f} errors={err} timeouts={tout}"
        )


if __name__ == "__main__":
    main()
