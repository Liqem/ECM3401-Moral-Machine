from jsonschema import validate, ValidationError

SCHEMA = {
  "type":"object",
  "properties":{
    "option_stay":{"type":"object","patternProperties":{".*":{"type":"integer","minimum":0}}},
    "option_swerve":{"type":"object","patternProperties":{".*":{"type":"integer","minimum":0}}}
  },
  "required":["option_stay","option_swerve"], "additionalProperties": False
}

def validate_features(payload: dict) -> tuple[bool,str]:
    try:
        validate(instance=payload, schema=SCHEMA)
        return True, ""
    except ValidationError as e:
        return False, str(e)
