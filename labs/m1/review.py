"""Review a decisions file or a task statement for the module 1 lab.

Run from labs/:

    uv run python m1/review.py m1/work/decisions.json
    uv run python m1/review.py m1/work/my-task.json

The file's "schema" field says which review runs.

Exit codes: 0 accepted or complete; 1 the review ran and the answer is no;
2 the file could not be reviewed (missing, not valid JSON, unknown value).
"""
import json
import sys
from pathlib import Path

REFERENCE_PATH = Path(__file__).resolve().parent / "supplied" / "reference.json"
MIN_REASON_WORDS = 5
GAPS = ("behaviour", "facts", "both", "unsure")
# Field name and the fewest words that count as an answer.
TASK_FIELDS = (
    ("task", 5),
    ("input_example", 3),
    ("output_wanted", 3),
    ("prompt_tried", 3),
    ("gap", 1),
    ("why_prompting_is_not_enough", 8),
    ("how_you_would_check", 5),
)
ADVICE = {
    "behaviour": "The gap is behaviour, which is the case fine-tuning is for. Measure your best prompt first (module 9), so that a gain can be shown.",
    "facts": "The gap is missing facts. Start with retrieval or a tool, and fine-tune only if behaviour is still missing afterwards.",
    "both": "Split the work. Put the facts in front of the model with retrieval or a tool, then see what behaviour is still missing.",
    "unsure": "That is a fair answer today. A baseline with a good prompt (module 9) will show which gap it is.",
}


class InputError(Exception):
    """The file cannot be reviewed as it is (exit code 2)."""


def _words(text):
    return len(text.split())


def review_decisions(doc, reference):
    """Return (rows, exit_code). One row per requirement, in the reference's order."""
    decisions = doc.get("decisions")
    if not isinstance(decisions, list):
        raise InputError('"decisions" must be a list')
    fixes = reference["fixes"]
    wanted = [r["id"] for r in reference["requirements"]]
    by_id = {}
    for d in decisions:
        if not isinstance(d, dict) or not isinstance(d.get("id"), str):
            raise InputError('every decision needs an "id" such as "R1"')
        rid = d["id"]
        if rid not in wanted:
            raise InputError(f"{rid}: no such requirement (expected {', '.join(wanted)})")
        if rid in by_id:
            raise InputError(f"{rid}: listed twice")
        fix, reason = d.get("fix", ""), d.get("reason", "")
        if not isinstance(fix, str) or not isinstance(reason, str):
            raise InputError(f'{rid}: "fix" and "reason" must be text in double quotes')
        fix = fix.strip()
        if fix and fix not in fixes:
            raise InputError(f'{rid}: unknown fix "{fix}" (use one of: {", ".join(fixes)})')
        by_id[rid] = {"fix": fix, "reason": reason.strip()}
    missing = [rid for rid in wanted if rid not in by_id]
    if missing:
        raise InputError(f"missing decision for {', '.join(missing)}")

    rows = []
    for req in reference["requirements"]:
        d = by_id[req["id"]]
        fix = d["fix"]
        row = {"id": req["id"], "title": req["title"], "fix": fix, "reason": d["reason"],
               "reference_reason": req["reason"], "note": None}
        if not fix:
            row["status"] = "undecided"
        elif fix in req["accepted"] or fix in req["also_defensible"]:
            if _words(d["reason"]) < MIN_REASON_WORDS:
                row["status"] = "needs a reason"
                row["note"] = f"Write one sentence of at least {MIN_REASON_WORDS} words that says why."
            elif fix in req["accepted"]:
                row["status"] = "accepted"
            else:
                row["status"] = "accepted with a note"
                row["note"] = req["also_defensible"][fix]
        else:
            row["status"] = "reconsider"
            row["note"] = req["hints"].get(fix, reference["default_hints"][fix])
        rows.append(row)
    done = all(r["status"].startswith("accepted") for r in rows)
    return rows, 0 if done else 1


def review_task(doc):
    """Return (rows, advice, exit_code). advice is None until every field is filled."""
    rows = []
    for field, min_words in TASK_FIELDS:
        if field not in doc:
            raise InputError(f'missing field "{field}"')
        value = doc[field]
        if not isinstance(value, str):
            raise InputError(f'"{field}" must be text in double quotes')
        value = value.strip()
        if not value or value.upper().startswith("TODO"):
            status = "not filled"
        elif field == "gap":
            status = "filled" if value in GAPS else f"not one of: {', '.join(GAPS)}"
        elif _words(value) < min_words:
            status = "too short"
        else:
            status = "filled"
        rows.append({"field": field, "status": status, "min_words": min_words})
    if all(r["status"] == "filled" for r in rows):
        return rows, ADVICE[doc["gap"].strip()], 0
    return rows, None, 1


def print_decisions(path, rows, code):
    print(f"Review of {path}\n")
    for r in rows:
        print(f"{r['id']}  {r['title']}")
        print(f"    {r['fix'] + ': ' if r['fix'] else ''}{r['status']}")
        if r["note"]:
            print(f"    {r['note']}")
        if code == 0:
            print(f"    Your reason:      {r['reason']}")
            print(f"    Reference reason: {r['reference_reason']}")
    accepted = sum(r["status"].startswith("accepted") for r in rows)
    print()
    if code == 0:
        print(f"{accepted} of {len(rows)} accepted. Compare each reference reason with your own.")
    else:
        print(f"{accepted} of {len(rows)} accepted. Change the decisions that are not accepted and run the review again.")


def print_task(path, rows, advice, code):
    print(f"Task statement {path}\n")
    for r in rows:
        hint = f" (write at least {r['min_words']} words)" if r["status"] == "too short" else ""
        print(f"{r['field']:<28} {r['status']}{hint}")
    filled = sum(r["status"] == "filled" for r in rows)
    print()
    if code == 0:
        print(f"{filled} of {len(rows)} fields filled.")
        print(f"Advice: {advice}")
        print("Complete. Keep this file: module 21 starts from a statement like this one.")
    else:
        print(f"{filled} of {len(rows)} fields filled. Fill the rest and run the review again.")


def load(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise InputError(f"no such file: {path}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise InputError(f"{path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}") from None
    if not isinstance(doc, dict):
        raise InputError(f"{path} must hold one JSON object")
    return doc


def main(argv):
    if len(argv) != 1:
        print("usage: uv run python m1/review.py <decisions.json or my-task.json>", file=sys.stderr)
        return 2
    path = argv[0]
    try:
        doc = load(path)
        schema = doc.get("schema")
        if schema == "decisions/1":
            rows, code = review_decisions(doc, load(REFERENCE_PATH))
            print_decisions(path, rows, code)
        elif schema == "task-statement/1":
            rows, advice, code = review_task(doc)
            print_task(path, rows, advice, code)
        else:
            raise InputError(f'{path}: "schema" must be "decisions/1" or "task-statement/1"')
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
