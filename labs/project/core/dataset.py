"""Checks and repairs for a set of training records: duplicates, leakage, the grouped split, support and teaching text.

Nothing here knows about a particular task. What a task adds is in tasks/<task-id>/: the rules that strip volatile
values (normalise.json), the signs that each cause leaves in the evidence (support.json), and the group key
(task.json). A record is a record/1 object (contract section 5.5).
"""
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path

from . import KitError
from .contract import task_dir
from .records import HEADER, sha256_of_lines, to_line


def load_function(path, name):
    """The function `name` from a Python file, for --impl: a learner's version of a kit function."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"--impl file not found: {path}")
    spec = importlib.util.spec_from_file_location("ft_dataset_impl", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    if not callable(getattr(module, name, None)):
        raise KitError(f"{path} has no function named {name}")
    return getattr(module, name)


def _dataset_config(task_id):
    task = json.loads((task_dir(task_id) / "task.json").read_text(encoding="utf-8"))
    config = task.get("dataset")
    if not isinstance(config, dict):
        raise KitError(f"task.json of {task_id} has no 'dataset' section yet")
    return config, task


def _task_json(task_id, key):
    config, _ = _dataset_config(task_id)
    path = task_dir(task_id) / config[key]
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"missing file: {path}") from None
    except json.JSONDecodeError as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def normalise_rules(task_id):
    """The task's rules for stripping volatile values: a list of {name, description, pattern, token}."""
    return _task_json(task_id, "normalise")["rules"]


def support_rules(task_id):
    """The task's signs for each cause: a list of {cause_code, signs: [{pattern, describes}]}."""
    return _task_json(task_id, "support")["causes"]


def group_key(task_id):
    return _dataset_config(task_id)[1]["group_key"]


def normalise(text, rules):
    """Replace each volatile value with its token, rule by rule in the order given."""
    for rule in rules:
        text = re.sub(rule["pattern"], lambda _m, token=rule["token"]: token, text)
    return text


def dedupe_key(record, rules):
    """A fingerprint of what a record says: its kind, its input and its target, with volatile values stripped.

    The record's IDs, blueprint and split are labels and are not part of it.
    """
    text = "\n".join([record["kind"], record["messages"][1]["content"], record["messages"][2]["content"]])
    return hashlib.sha256(normalise(text, rules).encode("utf-8")).hexdigest()


def duplicate_groups(records, key_fn):
    """Groups of two or more records with the same key, in the order their first member appears."""
    seen = {}
    for record in records:
        seen.setdefault(key_fn(record), []).append(record)
    return [group for group in seen.values() if len(group) > 1]


def leaks(records, group_key):
    """Groups that appear in more than one split: {group: {split: [record IDs]}}."""
    found = {}
    for record in records:
        found.setdefault(record[group_key], {}).setdefault(record["split"], []).append(record["record_id"])
    return {group: dict(sorted(splits.items())) for group, splits in sorted(found.items()) if len(splits) > 1}


def grouped_split(records, group_key, fractions, seed):
    """Give whole groups to each split. Return {split name: [records]} with each record's split set.

    The order is fixed so that two implementations agree: sort the group names, shuffle them with
    random.Random(seed), then walk the splits in the order of `fractions`. Each split takes round(groups * fraction)
    groups from the front of what is left; the last split takes the rest. Records keep the order they came in.
    """
    groups = sorted({record[group_key] for record in records})
    random.Random(seed).shuffle(groups)
    names = list(fractions)
    total = len(groups)
    owner = {}
    for index, name in enumerate(names):
        take = len(groups) if index == len(names) - 1 else round(total * fractions[name])
        for group in groups[:take]:
            owner[group] = name
        groups = groups[take:]
    result = {name: [] for name in names}
    for record in records:
        name = owner[record[group_key]]
        result[name].append({**record, "split": name})
    return result


def check_split_result(records, result, group_key):
    """What is wrong with the result of a split: a list of sentences, empty when it is fine."""
    if not isinstance(result, dict) or not all(isinstance(rows, list) for rows in result.values()):
        return ["the split must be a dict of split name to a list of records"]
    problems = []
    wanted = {r["record_id"] for r in records}
    placed = {}
    for name, rows in result.items():
        for row in rows:
            placed.setdefault(row["record_id"], []).append(name)
            if row.get("split") != name:
                problems.append(f"{row['record_id']} is in {name} but its split field says {row.get('split')}")
    for rid in sorted(wanted - set(placed)):
        problems.append(f"{rid} was lost: it is in no split")
    for rid, where in sorted(placed.items()):
        if rid not in wanted:
            problems.append(f"{rid} is in the split but was not in the input")
        elif len(where) > 1:
            problems.append(f"{rid} is placed {len(where)} times")
    label = group_key[:-3] if group_key.endswith("_id") else group_key
    flat = [row for rows in result.values() for row in rows]
    for group, splits in leaks(flat, group_key).items():
        problems.append(f"{label} {group} is in {' and '.join(splits)}")
    return problems


def evidence_blocks(user):
    """The evidence items of a rendered input, by ID."""
    headers = list(HEADER.finditer(user))
    return {h.group(1): user[h.end(): headers[i + 1].start() if i + 1 < len(headers) else len(user)]
            for i, h in enumerate(headers)}


def support_problem(record, causes):
    """Does the evidence an answer cites show a sign of the cause it names? Return (status, problem).

    status is supported, unsupported, unchecked (the task has no signs for that cause) or skipped (not a diagnosis).
    """
    if record.get("kind") != "diagnose":
        return "skipped", None
    try:
        answer = json.loads(record["messages"][2]["content"])
    except (json.JSONDecodeError, KeyError, IndexError):
        return "skipped", None
    if not isinstance(answer, dict) or answer.get("verdict") != "diagnosed":
        return "skipped", None
    rule = next((c for c in causes if c["cause_code"] == answer.get("cause_code")), None)
    if rule is None:
        return "unchecked", None
    blocks = evidence_blocks(record["messages"][1]["content"])
    cited = [i for i in answer.get("evidence_ids", []) if i in blocks]
    for sign in rule["signs"]:
        if any(re.search(sign["pattern"], blocks[i], re.MULTILINE) for i in cited):
            return "supported", None
    seen = "; ".join(sign["describes"] for sign in rule["signs"])
    return "unsupported", (f"{record['record_id']}: the answer names {answer['cause_code']} and cites {', '.join(cited) or 'nothing'}; "
                           f"none of the cited evidence shows any of its signs ({seen})")


def teaching_lines(seed_dir):
    """The lines of every bundle's teaching/*.md that are long enough to be recognised, with list marks and bold removed."""
    found = set()
    for path in sorted(Path(seed_dir).glob("*/teaching/*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = re.sub(r"^([-*+]|\d+\.)\s+", "", line.strip()).strip("*_ ")
            if len(line) >= 40:
                found.add(line)
    return sorted(found)


def teaching_leaks(records, lines):
    """Records that hold a whole line of a teaching file: {record ID: [lines]}."""
    found = {}
    for record in records:
        text = "\n".join(m["content"] for m in record["messages"])
        hits = [line for line in lines if line in text]
        if hits:
            found[record["record_id"]] = hits
    return found


def dataset_doc(name, task_id, splits, built_from, group_key):
    """The dataset/1 document for the splits written (contract section 5.5)."""
    def digest(rows):
        return sha256_of_lines([to_line(r) for r in rows])
    return {
        "schema": "dataset/1", "dataset": name, "task": task_id,
        "counts": {s: len(splits.get(s, [])) for s in ("train", "val", "test")},
        "sha256": {s: digest(splits.get(s, [])) for s in ("train", "val")},
        "built_from": built_from,
        "blueprints": {s: len({r[group_key] for r in splits.get(s, [])}) for s in ("train", "val")},
    }


def with_lengths(record, count):
    """A copy of the record with meta.tokens_in (system and user messages) and meta.tokens_out (the target) filled in.

    `count` turns a text into a number of tokens. The chat template's own tokens are not counted.
    """
    messages = record["messages"]
    tokens_in = count(messages[0]["content"]) + count(messages[1]["content"])
    return {**record, "meta": {**record["meta"], "tokens_in": tokens_in, "tokens_out": count(messages[2]["content"])}}


def lengths_report(rows, limit):
    """The count, the shortest, the median and the longest input in tokens, and the records over the limit."""
    values = sorted(r["meta"]["tokens_in"] for r in rows)
    longest = max(rows, key=lambda r: r["meta"]["tokens_in"])
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return {"count": len(rows), "min_in": values[0], "median_in": int(round(median)),
            "longest": {"record_id": longest["record_id"], "tokens_in": longest["meta"]["tokens_in"]},
            "over": [r["record_id"] for r in rows if r["meta"]["tokens_in"] > limit], "limit": limit}
