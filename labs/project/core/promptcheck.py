"""Worked examples for a prompt, and the check that a prompt holds nothing from the set it will be scored on.

Generic: no task knowledge. A "set" is a folder of bundles (shared/bundles/seed, shared/bundles/val). The training
set may supply examples; the protected set (the validation set) may not appear in a prompt (contract 7.1, 12.4).
"""
import json
import re
from pathlib import Path

from . import KitError
from .bundle import render_items

MIN_LINE = 40  # a line shorter than this is too generic to count as a copy
EXAMPLE_HEAD = re.compile(r"^Example \(from ([A-Za-z0-9-]+)\)\s*$", re.M)
PLACEHOLDER = "WRITE THIS"


def _index(folder):
    path = Path(folder) / "evidence" / "evidence.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["items"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as exc:
        raise KitError(f"{folder} has no readable evidence/evidence.json ({type(exc).__name__})") from None


def _item_text(folder, item):
    return (Path(folder) / "evidence" / item["path"]).read_text(encoding="utf-8")


def example_block(bundle_dir, item_ids, match):
    """One worked example: the chosen evidence items (only the lines matching `match`, if given) and the reviewed answer.

    Refuses an answer that cites an item the excerpt does not hold: the model would learn to cite what it cannot see.
    """
    folder = Path(bundle_dir)
    by_id = {item["id"]: item for item in _index(folder)}
    chosen = []
    for item_id in item_ids:
        if item_id not in by_id:
            raise KitError(f"{folder.name} has no evidence item {item_id}; it has {', '.join(sorted(by_id))}")
        item = by_id[item_id]
        text = _item_text(folder, item)
        if match:
            lines = [line for line in text.splitlines() if re.search(match, line)]
            if not lines:
                raise KitError(f"no line of {item_id} in {folder.name} matches {match!r}")
            text = "\n".join(lines)
        chosen.append({"id": item_id, "kind": item["kind"], "captured_s": item["captured_s"], "text": text})
    try:
        answer = json.loads((folder / "reference" / "answer.json").read_text(encoding="utf-8"))["answer"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        raise KitError(f"{folder.name} has no reference/answer.json to build an example from") from None
    missing = [i for i in answer.get("evidence_ids", []) if i not in item_ids]
    if missing:
        raise KitError(f"the reviewed answer of {folder.name} cites {', '.join(missing)}, which the excerpt does not hold; "
                       f"add it to --items (items given: {', '.join(item_ids)})")
    return (f"Example (from {folder.name})\nEvidence (excerpt):\n{render_items(chosen)}\n"
            f"Answer:\n{json.dumps(answer, ensure_ascii=False)}")


def load_set(folders):
    """Every bundle under the given parent folders: id, blueprint, split and its long evidence lines."""
    found = []
    for parent in folders:
        for folder in sorted(Path(parent).glob("*/bundle.json")):
            meta = json.loads(folder.read_text(encoding="utf-8"))
            lines = set()
            for item in _index(folder.parent):
                lines.update(l.strip() for l in _item_text(folder.parent, item).splitlines() if len(l.strip()) >= MIN_LINE)
            found.append({"id": meta["bundle_id"], "blueprint": meta.get("blueprint_id"), "split": meta.get("split"),
                          "lines": lines})
    return found


def check_prompt(text, *, training, protected):
    """Return {"examples": [bundle ids], "problems": [text]}. No problems means the prompt is clean."""
    problems = []
    examples = EXAMPLE_HEAD.findall(text)
    if not examples:
        problems.append("no worked example: a line 'Example (from <incident id>)' starts each one")
    if PLACEHOLDER in text:
        problems.append(f"the prompt still says {PLACEHOLDER}")
    train_ids = {b["id"] for b in training}
    protected_ids = {b["id"] for b in protected}
    for example in examples:
        if example in protected_ids:
            problems.append(f"example {example} is a validation incident: scoring on a case the prompt already holds measures memory")
        elif example not in train_ids:
            problems.append(f"example {example} is not a training-side incident")
    for bundle in protected:
        for name, label in ((bundle["id"], "incident id"), (bundle["blueprint"], "blueprint id")):
            listed = label == "incident id" and name in examples  # already reported above
            if name and not listed and re.search(rf"(?<![A-Za-z0-9-]){re.escape(name)}(?![A-Za-z0-9-])", text):
                problems.append(f"the prompt names validation {label} {name}")
    seen_train = set().union(*(b["lines"] for b in training)) if training else set()
    prompt_lines = {l.strip() for l in text.splitlines()}
    for bundle in protected:
        copied = [l for l in bundle["lines"] if l in prompt_lines and l not in seen_train]
        if copied:
            problems.append(f"{len(copied)} evidence line(s) copied from validation incident {bundle['id']}, for example: {sorted(copied)[0][:70]}")
    return {"examples": examples, "problems": problems}
