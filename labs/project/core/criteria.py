"""Checks a release-criteria file against the task's own, and freezes it (contract sections 5.9, 12.5).

A criteria file is valid when it fits criteria/1 and holds every criterion the task's criteria.json holds. The
thresholds are the author's own. Freezing records the file's checksum, so that a later edit is caught.
"""
import hashlib
import json
import re
from pathlib import Path

from . import KitError
from .schema import load_schema, validate


def _read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def check(path, *, task_dir, lock=None):
    """Return {"criteria", "problems", "sha256", "lock"}. lock is None, "frozen", "unchanged" or "changed"."""
    path, task_dir = Path(path), Path(task_dir)
    doc = _read_json(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entries = doc.get("criteria") if isinstance(doc, dict) else None
    entries = entries if isinstance(entries, list) else []
    names = [e.get("id", f"criterion {i + 1}") if isinstance(e, dict) else f"criterion {i + 1}" for i, e in enumerate(entries)]
    problems = []
    for problem in validate(doc, load_schema("criteria/1")):
        match = re.match(r"criteria\[(\d+)\]\.(.*)", problem)
        problems.append(f"{names[int(match.group(1))]}: {match.group(2)}" if match else problem)
    for name in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"{name}: appears more than once")
    task = _read_json(task_dir / "task.json")
    required = [e["id"] for e in _read_json(task_dir / task["criteria"])["criteria"]]
    for name in required:
        if name not in names:
            problems.append(f"{name}: this criterion is required and is missing")
    state = None
    if lock is not None and not problems:
        lock = Path(lock)
        if lock.is_file():
            frozen = _read_json(lock).get("sha256")
            state = "unchanged" if frozen == digest else "changed"
            if state == "changed":
                problems.append(f"{path} was edited after it was frozen in {lock}. Criteria are fixed before training starts")
        else:
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.write_text(json.dumps({"schema": "criteria-lock/1", "file": path.name, "sha256": digest, "ids": names}, indent=2) + "\n",
                            encoding="utf-8")
            state = "frozen"
    return {"criteria": entries, "problems": problems, "sha256": digest, "lock": state}
