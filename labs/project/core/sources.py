"""The source register and the dataset card (contract section 5.10).

A register has one row per source of data. A card says what a dataset is, in words, beside facts that are written for
you from the files so that they cannot drift. Nothing here knows about a particular task.
"""
import re

from .schema import load_schema, validate

CARD_SECTIONS = [
    ("What it is for", "say in one or two sentences what this dataset is good for and what it is not the real thing for"),
    ("What it must not be used for", "name at least one use that would be wrong, for example a release, or a test score"),
    ("Known limits", "say what is missing or weak: how many incidents stand behind it, who reviewed the labels"),
    ("Owner and licence terms", "say who owns it, who to ask, and what the licences in the register require of anyone who uses it"),
]
MIN_WORDS_CHARS = 20


def _row_name(doc, problem):
    match = re.match(r"sources\[(\d+)\]\.?(.*)", problem)
    if not match:
        return None, problem
    rows = doc.get("sources", [])
    index = int(match.group(1))
    name = rows[index].get("source_id") if index < len(rows) and isinstance(rows[index], dict) else None
    return name or f"row {index + 1}", match.group(2)


def register_problems(doc):
    """What is wrong with a register: a list of sentences, empty when it is fine."""
    if not isinstance(doc, dict):
        return ["the register must be a JSON object with a list of sources"]
    problems = []
    for text in validate(doc, load_schema("sources/1")):
        name, rest = _row_name(doc, text)
        if name is None:
            problems.append(text)
            continue
        field, _, message = rest.partition(": ")
        if field == "checked_on" and message.startswith("must match"):
            message = "must be a date written like 2026-12-27"
        problems.append(f"{name}: {field} {message}" if message else f"{name}: {rest}")
    rows = [r for r in doc.get("sources", []) if isinstance(r, dict)]
    seen = set()
    for row in rows:
        sid = row.get("source_id")
        if sid in seen:
            problems.append(f"{sid}: the source ID is used twice")
        seen.add(sid)
        licence = str(row.get("licence") or "")
        if row.get("use") == "training" and licence.strip().lower() in ("unknown", "none", "n/a"):
            problems.append(f"{sid}: a source used for training needs a known licence, not {licence!r}")
        if row.get("use") == "excluded" and not (row.get("note") or "").strip():
            problems.append(f"{sid}: an excluded source needs a note that says why")
        if licence.upper().startswith("CC-BY") and not (row.get("attribution") or "").strip():
            problems.append(f"{sid}: licence {licence} asks for credit, so attribution must say whom to credit")
    return problems


def register_lines(doc):
    return [f"{r['source_id']}  {r['use']}  {r['licence']}  {r['name']}" for r in doc["sources"]]


def card_skeleton(dataset, register):
    """The text of a new card: facts from dataset.json and the register, and four sections left to write."""
    lines = [f"# Dataset card: {dataset['dataset']}", "", "## Contents", "", f"- task: {dataset['task']}"]
    for split in ("train", "val"):
        blueprints = dataset.get("blueprints", {}).get(split)
        tail = f" in {blueprints} blueprints" if blueprints is not None else ""
        lines.append(f"- {split}: {dataset['counts'][split]} records{tail}")
    lines += [f"- test: {dataset['counts']['test']} records (the test set is sealed and is not part of this dataset)",
              f"- sha256 of the training file's sorted lines: {dataset['sha256']['train']}",
              f"- sha256 of the validation file's sorted lines: {dataset['sha256']['val']}",
              f"- built from: {dataset['built_from']}", "", "## Sources", ""]
    for row in register["sources"]:
        lines.append(f"- {row['source_id']} ({row['use']}): {row['licence']}")
    for title, hint in CARD_SECTIONS:
        lines += ["", f"## {title}", "", f"WRITE THIS: {hint}."]
    return "\n".join(lines) + "\n"


def _sections(text):
    parts = re.split(r"^## (.+)$", text, flags=re.MULTILINE)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def card_problems(text, dataset):
    """What is wrong with a card: a missing section, a section still to write, or a count that is not the dataset's."""
    problems = []
    sections = _sections(text)
    for title, _ in CARD_SECTIONS:
        if title not in sections:
            problems.append(f"the section '{title}' is missing")
        elif "WRITE THIS" in sections[title]:
            problems.append(f"the section '{title}' still says WRITE THIS")
        elif len(sections[title].strip()) < MIN_WORDS_CHARS:
            problems.append(f"the section '{title}' is too short to say anything")
    contents = sections.get("Contents", "")
    for split in ("train", "val"):
        found = re.search(rf"^- {split}: (\d+) records", contents, flags=re.MULTILINE)
        want = dataset["counts"][split]
        if not found:
            problems.append(f"Contents has no line '- {split}: N records'")
        elif int(found.group(1)) != want:
            problems.append(f"Contents says {split}: {found.group(1)} records; dataset.json says {want}")
    return problems
