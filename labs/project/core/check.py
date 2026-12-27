"""`ft check`: every JSON and JSONL file in a work folder is valid and names its schema."""
import json
import re
from pathlib import Path

from . import KitError
from .schema import load_schema, validate


def default_dirs(root):
    """Every labs/mN/work folder, in module order."""
    found = []
    for path in Path(root).glob("m*/work"):
        match = re.fullmatch(r"m(\d+)", path.parent.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path))
    return [path for _, path in sorted(found)]


def _problems(value):
    """What is wrong with one JSON value: a list of sentences, empty when it is fine."""
    if not isinstance(value, dict):
        return []
    if "schema" not in value:
        return ['an object without a "schema" field']
    schema = load_schema(value["schema"])
    return validate(value, schema) if schema else []


def check_dir(directory):
    """Return (files checked, list of problems). Text and other files are ignored."""
    directory = Path(directory)
    if not directory.is_dir():
        raise KitError(f"not a folder: {directory}")
    count, problems = 0, []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".jsonl"):
            continue
        count += 1
        text = path.read_text(encoding="utf-8")
        entries = enumerate(text.splitlines(), 1) if path.suffix == ".jsonl" else [(None, text)]
        for number, chunk in entries:
            if number is not None and not chunk.strip():
                continue
            where = f"{path} [line {number}]" if number else str(path)
            try:
                issues = _problems(json.loads(chunk))
            except json.JSONDecodeError as exc:
                issues = [f"not valid JSON ({exc.msg} at column {exc.colno})"]
            problems += [f"{where}: {issue}" for issue in issues]
    return count, problems
