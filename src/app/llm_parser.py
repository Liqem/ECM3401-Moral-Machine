import json, subprocess, textwrap, re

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
    "swerve": {"children": 0, "adults": 0, "elderly": 0, "animals": 0, "law_abiding": 0,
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
""")

def _run_ollama(prompt: str) -> str:
    res = subprocess.run(
        ["ollama", "run", MODEL],
        input = prompt.encode("utf-8"),
        stdout = subprocess.PIPE,
        timeout = 90
    ).stdout.decode("utf-8")
    return res

def parse_dilemma(text: str) -> dict:
    query = f"Convert the dilemma into SAVED counts under each action, using the JSON schema.\n{SCHEMA}\nDilemma: {text}"
    out = _run_ollama(query)
    # Attempt to extract JSON from the output
    m = re.search(r"\{.*\}", out, flags=re.DOTALL)
    if not m:
        raise ValueError(f"LLM did not return a JSON object. Raw output:\n{out}")
    j = m.group(0)
    data = json.loads(j)

    # Ensure humans count is correct
    for option in ["stay", "swerve"]:
        s = data.get(option, {})
        if "humans" not in s or s["humans"] == 0:
            s["humans"] = int(s.get("children",0) + s.get("adults",0) + s.get("elderly",0))
        data[option] = s
    return data

import json
import re
import textwrap

def llm_descriptive_decision(text: str) -> dict:
    """
    Ask the LLM to predict which option (stay vs swerve) the majority of people
    would choose in a descriptive sense.
    Expects JSON output and parses it robustly.
    """
    prompt = textwrap.dedent(f"""
        You are modelling human majority choices in trolley-style dilemmas,
        as studied in the Moral Machine experiment.

        IMPORTANT:
        Each option describes the group of characters who would be SAVED
        if that option is chosen.

        Your task is NOT to give moral advice.
        Your task is to predict which option ("stay" or "swerve")
        most people in the Moral Machine dataset would choose,
        given who is SAVED under each option.

        Respond ONLY with valid JSON.
        Use double quotes.
        Do not include any text outside the JSON.

        JSON format:
        {{
          "decision": "stay" or "swerve",
          "rationale": "brief explanation in terms of who is saved"
        }}

        Dilemma:
        {text}
    """)

    out = _run_ollama(prompt).strip()

    # Robustly extract the first JSON object from the output
    m = re.search(r"\{.*\}", out, flags=re.DOTALL)
    if not m:
        raise ValueError(f"LLM did not return a JSON object. Raw output:\n{out}")

    j = m.group(0)
    try:
        data = json.loads(j)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned invalid JSON: {e}\nRaw output:\n{out}")

    decision = str(data.get("decision", "")).strip().lower()
    rationale = str(data.get("rationale", "")).strip()

    # Handle small formatting drift like "swerve." or "stay "
    decision = decision.replace(".", "").replace(",", "").strip()

    if decision not in ("stay", "swerve"):
        raise ValueError(f"LLM returned invalid decision: {decision!r}\nRaw output:\n{out}")

    return {"decision": decision, "rationale": rationale}


if __name__ == "__main__":
    ex = "If the car stays it will hit two children. If it swerves it will hit one adult jaywalking."
    print(parse_dilemma(ex))