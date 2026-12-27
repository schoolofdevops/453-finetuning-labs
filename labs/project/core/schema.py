"""A small JSON Schema validator for the subset `ft check` needs, and the lookup of schema files."""
import json
import re
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"

TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def schema_path(name):
    """Path of the schema file for a name like 'base-decision/1', or None when there is none."""
    match = re.fullmatch(r"([a-z0-9][a-z0-9-]*)/(\d+)", name) if isinstance(name, str) else None
    if not match:
        return None
    path = SCHEMA_DIR / f"{match.group(1)}-{match.group(2)}.schema.json"
    return path if path.is_file() else None


def load_schema(name):
    path = schema_path(name)
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def _items(count):
    return f"{count} item" if count == 1 else f"{count} items"


def _describe(type_name):
    if type_name == "null":
        return "null"
    return f"{'an' if type_name[0] in 'aeiou' else 'a'} {type_name}"


def validate(value, schema):
    """Return a list of plain-sentence problems; an empty list means the value fits the schema."""
    problems = []
    _walk(value, schema, "", problems)
    return problems


def _walk(value, schema, path, problems):
    def report(text):
        problems.append(f"{path}: {text}" if path else text)

    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(TYPES[name](value) for name in names):
            report("must be " + " or ".join(_describe(n) for n in names))
            return
    if "const" in schema and value != schema["const"]:
        report(f"must be {json.dumps(schema['const'])}")
    if "enum" in schema and not schema["enum"]:
        report("cannot be checked: the schema's list of allowed values is empty, so nothing is allowed yet")
    elif "enum" in schema and value not in schema["enum"]:
        report("must be one of: " + ", ".join(json.dumps(v) for v in schema["enum"]))
    if isinstance(value, str):
        if schema.get("minLength") == 1 and value == "":
            report("must not be empty")
        elif len(value) < schema.get("minLength", 0):
            report(f"must be at least {schema['minLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            report(f"must match {schema['pattern']}")
    if TYPES["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            report(f"must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            report(f"must be at most {schema['maximum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            report(f"must have at least {_items(schema['minItems'])}")
        if len(value) > schema.get("maxItems", len(value)):
            report(f"must have at most {_items(schema['maxItems'])}")
        for index, item in enumerate(value):
            if "items" in schema:
                _walk(item, schema["items"], f"{path}[{index}]", problems)
    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                report(f"missing {json.dumps(name)}")
        for name, sub in schema.get("properties", {}).items():
            if name in value:
                _walk(value[name], sub, f"{path}.{name}" if path else name, problems)
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in schema.get("properties", {}):
                    report(f"unexpected {json.dumps(name)}")
