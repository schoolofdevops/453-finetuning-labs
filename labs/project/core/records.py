"""Builds and checks training records (contract sections 5.2 and 5.5).

Nothing here knows about a particular task. What a task adds is in tasks/<task-id>/: its builder (build.py), its
redaction rules, the schema of each kind's target and its prompts, all named by the `records` key of task.json.
A record is stored only when check_record() finds nothing wrong with it.
"""
import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import KitError
from .bundle import _id_order
from .bundlecheck import _items, _read_json
from .contract import task_dir, validate_answer, load_rules
from .schema import load_schema, validate

HEADER = re.compile(r"^\[([A-Z]+[0-9]+)\] ", re.MULTILINE)


@dataclass(frozen=True)
class Bundle:
    """What a record may be built from: bundle.json, the evidence items with their text, and the reference answer.

    The teaching folder is never read.
    """
    path: Path
    id: str
    meta: dict
    items: list = field(repr=False)
    reference: dict = field(repr=False)


def load_bundle(folder):
    folder = Path(folder)
    meta = _read_json(folder / "bundle.json")
    items = [{k: item[k] for k in ("id", "kind", "captured_s", "text")} for item in _items(folder)]
    items.sort(key=_id_order)
    reference_path = folder / "reference" / "answer.json"
    if not reference_path.is_file():
        raise KitError(f"no reference/answer.json in {folder}: a record needs the reviewed answer")
    reference = _read_json(reference_path)
    if not isinstance(reference, dict) or not isinstance(reference.get("answer"), dict):
        raise KitError(f"{reference_path} has no answer object")
    return Bundle(path=folder, id=str(meta.get("bundle_id", folder.name)), meta=meta, items=items, reference=reference)


def records_config(task_id):
    task = json.loads((task_dir(task_id) / "task.json").read_text(encoding="utf-8"))
    config = task.get("records")
    if not isinstance(config, dict):
        raise KitError(f"task.json of {task_id} has no 'records' section yet")
    return config


def redaction_rules(task_id):
    path = task_dir(task_id) / records_config(task_id)["redaction"]
    doc = _read_json(path)
    return doc["rules"]


def prompt_text(task_id, prompt_id):
    path = task_dir(task_id) / "prompts" / f"{prompt_id}.md"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in path.parent.glob("*.md")))
        raise KitError(f"unknown prompt {prompt_id!r}; available: {known}")
    return path.read_text(encoding="utf-8").strip()


def _matches(text, rules):
    """Yield (rule kind, match) for each secret-looking value; text that is already a marker is skipped."""
    for rule in rules:
        for found in re.finditer(rule["pattern"], text):
            if not found.group("secret").startswith("[REDACTED:"):
                yield rule["kind"], found


def redact(text, rules):
    """Return (text with each secret-looking value replaced by [REDACTED:<kind>], the kinds replaced, in order)."""
    done = []
    for rule in rules:
        def swap(found, kind=rule["kind"]):
            if found.group("secret").startswith("[REDACTED:"):
                return found.group(0)
            done.append(kind)
            start, end = found.span("secret")
            whole = found.start()
            return found.group(0)[: start - whole] + f"[REDACTED:{kind}]" + found.group(0)[end - whole:]
        text = re.sub(rule["pattern"], swap, text)
    return text, done


def scan(text, rules):
    """How many secret-looking values the rules still find in a text, by kind."""
    counts = {}
    for kind, _ in _matches(text, rules):
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


def _as_list(value):
    return value if isinstance(value, list) else [value] if isinstance(value, str) else []


def check_record(record, bundle, task_id):
    """Return the problems that stop a record from being stored: a list of sentences, empty when it is fine.

    Order: the record's own shape; the response as JSON and as the task's contract; every ID and quotation the
    response uses is in the input; no secret-looking value anywhere in the record. A leak is reported by rule and
    message and never by value.
    """
    rid = record.get("record_id", "?") if isinstance(record, dict) else "?"
    problems = [f"{rid}: {p}" for p in validate(record, load_schema("record/1"))]
    if problems:
        return problems
    config = records_config(task_id)
    messages = record["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        problems.append(f"{rid}: messages: the roles must be system, user, assistant in that order")
    schema_name = config["targets"].get(record["kind"])
    if not schema_name:
        return problems + [f"{rid}: kind: {record['kind']} is not a kind of this task ({', '.join(config['targets'])})"]
    try:
        target = json.loads(messages[2]["content"])
    except json.JSONDecodeError as exc:
        problems.append(f"{rid}: assistant: the response is not valid JSON ({exc.msg} at column {exc.colno})")
        target = None
    if target is not None:
        schema = _read_json(task_dir(task_id) / schema_name)
        ids = {item["id"] for item in bundle.items}
        problems += [f"{rid}: {p}" for p in validate_answer(target, ids, schema=schema, rules=load_rules(task_id))]
        if isinstance(target, dict):
            problems += _traceable(rid, target, messages[1]["content"], config)
    for message in messages:
        for kind, count in scan(message["content"], redaction_rules(task_id)).items():
            problems.append(f"{rid}: the {message['role']} message still holds a secret-looking value "
                            f"(rule {kind}, {count} {'time' if count == 1 else 'times'}); the value is not shown")
    return problems


def _traceable(rid, target, user, config):
    """Every ID the response cites is in the input, and every quotation is in the item it names."""
    problems = []
    headers = list(HEADER.finditer(user))
    blocks = {h.group(1): user[h.end(): headers[i + 1].start() if i + 1 < len(headers) else len(user)]
              for i, h in enumerate(headers)}
    have = ", ".join(sorted(blocks, key=lambda i: _id_order({"id": i})))
    for name in config["cite_fields"]:
        for ident in _as_list(target.get(name)):
            if ident not in blocks:
                problems.append(f"{rid}: {name}: {ident} is not in the input (the input has {have or 'no evidence'})")
    for spec in config.get("quotes", []):
        quote, source = target.get(spec["quote"]), target.get(spec["from"])
        if isinstance(quote, str) and isinstance(source, str) and source in blocks and quote not in blocks[source]:
            problems.append(f"{rid}: {spec['quote']}: the text is not in {source} of the input")
    return problems


def load_builder(path):
    """The build_record function of a Python file."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"builder file not found: {path}")
    spec = importlib.util.spec_from_file_location("ft_record_builder", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    if not callable(getattr(module, "build_record", None)):
        raise KitError(f"{path} has no function named build_record")
    return module.build_record


def task_builder(task_id):
    return load_builder(task_dir(task_id) / records_config(task_id)["builder"])


def build(bundles, kinds, task_id, builder, prompt_id=None):
    """Build one record per bundle and kind. Return (records, problems); a failed record is still in `records`."""
    config = records_config(task_id)
    records, problems = [], []
    for bundle in bundles:
        for kind in kinds:
            chosen = prompt_id or config["prompts"][kind]
            prompt_text(task_id, chosen)  # an unknown prompt is a setup problem
            try:
                record = builder(bundle, kind, chosen)
            except KitError:
                raise
            except Exception as exc:
                raise KitError(f"build_record() raised {type(exc).__name__} for {bundle.id} ({kind}): {exc}") from None
            if not isinstance(record, dict):
                raise KitError(f"build_record() must return a dict, not {type(record).__name__}, for {bundle.id} ({kind})")
            records.append(record)
            problems += check_record(record, bundle, task_id)
    return records, problems


def to_line(record):
    return json.dumps(record, ensure_ascii=False)


def sha256_of_lines(lines):
    """The hash of the sorted lines of a records file (contract section 5.5)."""
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
