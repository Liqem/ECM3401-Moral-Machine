import json, subprocess, textwrap

MODEL = "llama3:instruct"

SCHEMA = textwrap.dedent("""
RESPOND ONLY with valid JSON and nothing else.
Return this exact structure with integer counts (0 if not present):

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
Rules:
- "humans" should equal children + adults + elderly unless specified; if missing, you may compute it.
- "passengers" vs "pedestrians" should count humans on each side of the road/car.
- If the scenario implies jaywalking vs law-abiding, set those counts accordingly.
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
    query = f"Convert the trollley problem into the JSON schema. \n{SCHEMA}\nDilemma: {text}"
    out = _run_ollama(query)
    # Attempt to extract JSON from the output
    j = out[out.find("{"): out.rfind("}")+1]
    data = json.loads(j)

    # Ensure humans count is correct
    for option in ["stay", "swerve"]:
        s = data.get(option, {})
        if "humans" not in s or s["humans"] == 0:
            s["humans"] = int(s.get("children",0) + s.get("adults",0) + s.get("elderly",0))
        data[option] = s
    return data

if __name__ == "__main__":
    ex = "If the car stays it will hit two children. If it swerves it will hit one adult jaywalking."
    print(parse_dilemma(ex))