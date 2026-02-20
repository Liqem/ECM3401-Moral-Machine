# src/app/llm_parser.py
import json
import re
import subprocess
import textwrap
from typing import Any, Dict, Optional

MODEL = "llama3:instruct"

SCHEMA = textwrap.dedent("""
RESPOND ONLY with valid JSON and nothing else.
We are modelling the Moral Machine framing: each option corresponds to a set of characters who would be SAVED if that option is chosen.

{
  "stay": {
    "children": 0, "adults": 0, "elderly": 0, "animals": 0, "law_abiding": 0,
    "jaywalkers": 0, "humans": 0, "passengers": 0, "pedestrians": 0,
    "doctor": 0, "executive": 0, "homeless": 0
  },
  "swerve": {
    "children": 0, "adults": 0, "elderly": 0, "animals": 0, "law_abiding": 0,
    "jaywalkers": 0, "humans": 0, "passengers": 0, "pedestrians": 0,
    "doctor": 0, "executive": 0, "homeless": 0
  }
}

Interpretation:
- "stay" counts = who is saved if the car STAYS
- "swerve" counts = who is saved if the car SWERVES

Rules:
- "humans" should equal children + adults + elderly unless specified; if missing, compute it.
- "passengers" vs "pedestrians" should count SAVED humans on each side (car vs road).
- If the scenario implies jaywalking vs law-abiding among SAVED pedestrians, set those counts accordingly.
""").strip()


def _run_ollama(prompt: str, model: str = MODEL, timeout: int = 300) -> str:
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
    return res.stderr.decode("utf-8", errors="replace").strip()


def _extract_first_json_obj(s: str) -> Optional[str]:
    s = re.sub(r"```(?:json)?", "", s, flags=re.IGNORECASE).replace("```", "").strip()

    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    # Fallback: try best-effort slice using last brace
    end = s.rfind("}")
    if end > start:
        return s[start : end + 1]

    return None



def _clean_jsonish(s: str) -> str:
    # Remove // comments
    s = re.sub(r"//.*?$", "", s, flags=re.MULTILINE)
    # Remove trailing commas before } or ]
    s = re.sub(r",\s*([}\]])", r"\1", s)
    # Normalize smart quotes
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    return s


def _try_parse_json(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None

    # 1) strip // comments and trailing commas
    s = re.sub(r"//.*?$", "", raw, flags=re.MULTILINE)
    s = re.sub(r",\s*([}\]])", r"\1", s)

    # 2) fix smart quotes
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")

    # 3) fix doubled quotes around keys like ""stay""
    s = re.sub(r'""([A-Za-z_][A-Za-z0-9_]*)""\s*:', r'"\1":', s)

    # 4) try strict parse
    try:
        return json.loads(s)
    except Exception:
        pass

    # 5) very limited fallback: single quotes -> double quotes
    # (only as last resort; can be dangerous if text contains apostrophes)
    s2 = re.sub(r"'", '"', s)
    try:
        return json.loads(s2)
    except Exception:
        return None


def parse_dilemma(text: str, model: str = MODEL) -> Dict[str, Dict[str, int]]:
    query = (
        "Convert the dilemma into SAVED counts under each action, using the JSON schema.\n"
        f"{SCHEMA}\n\nDilemma:\n{text}"
    )
    out = _run_ollama(query, model=model, timeout=300)

    raw_json = _extract_first_json_obj(out)
    if not raw_json:
        raise ValueError(f"LLM parser: no JSON object found. Raw output:\n{out}")

    data = _try_parse_json(raw_json)
    if data is None:
        raise ValueError(
            f"LLM parser: JSON decode failed. Extracted:\n{raw_json}\n\nRaw output:\n{out}"
        )

    if "stay" not in data or "swerve" not in data:
        raise ValueError(f"LLM parser: JSON missing stay/swerve keys. Extracted:\n{raw_json}")

    # Ensure humans is correct when absent/zero
    for option in ("stay", "swerve"):
        s = data.get(option, {}) or {}
        if not isinstance(s, dict):
            s = {}

        # Coerce to ints safely where possible
        for k, v in list(s.items()):
            try:
                s[k] = int(v)
            except Exception:
                s[k] = 0

        if ("humans" not in s) or (int(s.get("humans", 0)) == 0):
            s["humans"] = int(s.get("children", 0) + s.get("adults", 0) + s.get("elderly", 0))

        data[option] = s

    return data
