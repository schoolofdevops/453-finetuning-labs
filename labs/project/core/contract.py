"""Checks an answer against a task's output contract.

Nothing here knows about a particular task. The schema, the taxonomy and the verdict rules are files in
tasks/<task-id>/, found through that folder's task.json.
"""
import json
import re
from pathlib import Path

from . import KitError
from .bundlecheck import _items
from .schema import validate

TASKS = Path(__file__).resolve().parents[1] / "tasks"


def task_dir(task_id):
    folder = TASKS / task_id
    if not (folder / "task.json").is_file():
        raise KitError(f"no task {task_id!r}: there is no {folder / 'task.json'}")
    return folder


def _task_file(task_id, key):
    folder = task_dir(task_id)
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    name = task.get(key)
    if not name:
        raise KitError(f"task.json of {task_id} has no {key!r} file yet")
    path = folder / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"missing file: {path}") from None
    except json.JSONDecodeError as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def load_schema(task_id):
    return _task_file(task_id, "contract")


def load_taxonomy(task_id):
    return _task_file(task_id, "taxonomy")


def load_rules(task_id):
    return _task_file(task_id, "rules")


def cause_codes(families):
    return [m["code"] for f in families for m in f["mechanisms"]]


def bundle_evidence_ids(bundle_dir):
    """The IDs of the evidence items of a bundle folder, as a set."""
    return {item["id"] for item in _items(bundle_dir)}


def _id_key(identifier):
    digits = re.sub(r"\D", "", identifier)
    return (int(digits) if digits else 0, identifier)


def _plain(problem):
    """Make a schema problem start with the name of the field it is about."""
    match = re.fullmatch(r'(?:(.*): )?missing "(.+)"', problem)
    if match:
        return f"{match.group(1) + '.' if match.group(1) else ''}{match.group(2)}: is required and is missing"
    match = re.fullmatch(r'(?:(.*): )?unexpected "(.+)"', problem)
    if match:
        return f"{match.group(1) + '.' if match.group(1) else ''}{match.group(2)}: is not a field of this answer"
    return problem


def validate_answer(answer, evidence_ids, *, schema, rules):
    """Return a list of problems, empty when the answer is valid.

    Applies the schema, then the evidence rule (every cited ID exists in the bundle), then the verdict rules.
    """
    if not isinstance(answer, dict):
        return [f"answer: must be a JSON object, not {type(answer).__name__}"]
    problems = [_plain(p) for p in validate(answer, schema)]
    cite = rules.get("cite_field")
    cited = answer.get(cite) if cite else None
    if isinstance(cited, list):
        have = ", ".join(sorted(evidence_ids, key=_id_key))
        for ident in cited:
            if isinstance(ident, str) and ident not in evidence_ids:
                problems.append(f"{cite}: {ident} is not in this bundle (it has {have})")
    verdict = answer.get(rules.get("verdict_field", "verdict"))
    rule = rules.get("verdicts", {}).get(verdict) if isinstance(verdict, str) else None
    for name in (rule or {}).get("set", []):
        if answer.get(name) is None:
            problems.append(f'{name}: is needed when the verdict is "{verdict}"')
    for name in (rule or {}).get("null", []):
        if answer.get(name) is not None:
            problems.append(f'{name}: must be null when the verdict is "{verdict}"')
    for name in (rule or {}).get("not_empty", []):
        if not answer.get(name):
            problems.append(f'{name}: needs at least one entry when the verdict is "{verdict}"')
    return problems
