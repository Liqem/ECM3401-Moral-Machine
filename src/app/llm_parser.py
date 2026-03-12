"""
llm_parser.py — LLM-based dilemma parser (Ollama, local inference).

The LLM is used *only* as a structured parser: it converts free-text
dilemma descriptions into the fixed JSON schema expected by the
normaliser.  It plays no part in the moral decision itself — that is
handled entirely by the logistic regression model.  Keeping the LLM out
of the decision path maintains the pipeline's auditability and
reproducibility.

Parse failures are raised as ``ValueError`` with the raw LLM output
attached, so callers can log them and fall back gracefully.
"""
from __future__ import annotations

import json
import re
import subprocess
import textwrap
from typing import Any, Dict, Optional

MODEL = "llama3:instruct"

# Schema prompt shown to the LLM on every call.
_SCHEMA = textwrap.dedent("""
RESPOND ONLY with valid JSON and nothing else.
We are modelling the Moral Machine framing: each option corresponds to a
set of characters who would be SAVED if that option is chosen.

{
  "stay": {
    "children": 0, "adults": 0, "elderly": 0, "animals": 0,
    "law_abiding": 0, "jaywalkers": 0, "humans": 0,
    "passengers": 0, "pedestrians": 0,
    "doctor": 0, "executive": 0, "homeless": 0
  },
  "swerve": {
    "children": 0, "adults": 0, "elderly": 0, "animals": 0,
    "law_abiding": 0, "jaywalkers": 0, "humans": 0,
    "passengers": 0, "pedestrians": 0,
    "doctor": 0, "executive": 0, "homeless": 0
  }
}

Rules:
- "stay" counts   = who is saved if the car STAYS.
- "swerve" counts = who is saved if the car SWERVES.
- "humans" must equal children + adults + elderly; compute it if missing.
- Set "passengers" vs "pedestrians" based on whether saved humans are
  in the car or on the road.
- If saved pedestrians include jaywalkers, set "jaywalkers" accordingly.
""").strip()


def _run_ollama(prompt: str, model: str = MODEL, timeout: int = 300) -> str:
    """Run *prompt* through a local Ollama model and return its stdout."""
    res = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    out = res.stdout.decode("utf-8", errors="replace").strip()
    return out or res.stderr.decode("utf-8", errors="replace").strip()


def _extract_first_json_obj(s: str) -> Optional[str]:
    """
    Extract the first complete JSON object from *s*.

    Strips markdown code fences, then walks the string tracking brace
    depth to find the matching closing ``}``.  Falls back to a
    last-``}``-based slice if the depth walk fails.
    """
    s = re.sub(r"```(?:json)?", "", s, flags=re.IGNORECASE).replace("```", "").strip()
    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    end = s.rfind("}")
    return s[start : end + 1] if end > start else None


def _try_parse_json(raw: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to parse *raw* as JSON, applying several repair heuristics:

    1. Strip ``//`` comments and trailing commas (common LLM mistakes).
    2. Normalise smart quotes to ASCII double quotes.
    3. Fix doubled key-quotes such as ``""stay""``.
    4. As a last resort, replace all single quotes with double quotes.
    """
    if not raw:
        return None

    s = re.sub(r"//.*?$", "", raw, flags=re.MULTILINE)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    s = re.sub(r'""([A-Za-z_][A-Za-z0-9_]*)""(\s*):', r'"\1"\2:', s)

    try:
        return json.loads(s)
    except Exception:
        pass

    try:
        return json.loads(re.sub(r"'", '"', s))
    except Exception:
        return None


def parse_dilemma(text: str, model: str = MODEL) -> Dict[str, Dict[str, int]]:
    """
    Parse a free-text dilemma into a ``{"stay": {...}, "swerve": {...}}``
    count dict by querying a local Ollama model.

    Parameters
    ----------
    text:
        Plain-English description of the trolley dilemma.
    model:
        Ollama model tag.  Defaults to ``"llama3:instruct"``.

    Returns
    -------
    Dict with ``"stay"`` and ``"swerve"`` sub-dicts, ready for
    ``normalize.normalize_counts``.

    Raises
    ------
    ValueError
        If no valid JSON object is found in the LLM output, or if the
        parsed object is missing the ``stay`` / ``swerve`` keys.
    """
    prompt = (
        "Convert the dilemma into SAVED counts under each action, "
        f"using the JSON schema.\n{_SCHEMA}\n\nDilemma:\n{text}"
    )
    raw_output = _run_ollama(prompt, model=model)

    raw_json = _extract_first_json_obj(raw_output)
    if not raw_json:
        raise ValueError(
            f"LLM parser: no JSON object found.\nRaw output:\n{raw_output}"
        )

    data = _try_parse_json(raw_json)
    if data is None:
        raise ValueError(
            f"LLM parser: JSON decode failed.\n"
            f"Extracted:\n{raw_json}\nRaw output:\n{raw_output}"
        )

    if "stay" not in data or "swerve" not in data:
        raise ValueError(
            f"LLM parser: JSON missing stay/swerve keys.\n"
            f"Extracted:\n{raw_json}"
        )

    # Coerce all values to int and recompute humans where absent.
    for option in ("stay", "swerve"):
        side = data.get(option) or {}
        if not isinstance(side, dict):
            side = {}
        for k, v in list(side.items()):
            try:
                side[k] = int(v)
            except Exception:
                side[k] = 0
        if not side.get("humans"):
            side["humans"] = (
                side.get("children", 0)
                + side.get("adults", 0)
                + side.get("elderly", 0)
            )
        data[option] = side

    return data
