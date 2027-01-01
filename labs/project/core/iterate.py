"""The two files a learner writes in module 14, read against the work folder beside them: change-log/1 and release-candidate/1.

A file that still holds the starter's empty fields is "not filled in yet", said in one sentence. A full one is checked against the
run manifests and score files of its own work folder, so the files can be moved from a notebook to a laptop.
"""
import re
from pathlib import Path

from .trainread import _read_json, _train_manifests, checkpoint_tables  # noqa: F401

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _empty(value):
    return value is None or (isinstance(value, str) and not value.strip()) or (isinstance(value, (list, dict)) and not value)


def _unfilled_change_log(doc):
    names = [n for n in ("from_run", "to_run") if _empty(doc.get(n))]
    bucket = doc.get("bucket")
    if not isinstance(bucket, dict):
        names.append("bucket")
    else:
        names += [f"bucket.{n}" for n in ("label", "error_type", "count") if _empty(bucket.get(n))]
    changes = doc.get("changes")
    if _empty(changes):
        names.append("changes")
    elif isinstance(changes, list):
        for index, item in enumerate(changes):
            if isinstance(item, dict):
                names += [f"changes[{index}].{n}" for n in ("what", "why") if _empty(item.get(n))]
    if _empty(doc.get("result")):
        names.append("result")
    return names


def _unfilled_candidate(doc):
    return [n for n in ("run_id", "step", "adapter_sha256", "compared_with", "metrics", "reason") if _empty(doc.get(n))]


HINTS = {
    "change-log/1": "Name the two training runs, the bucket you worked on (label, error type, count), what you changed and why, and "
                    "the result in one sentence",
    "release-candidate/1": "Name the run and the step you would release, its checksum, the other training run you compared it with, "
                           "the metrics you used and one sentence of reason",
}


def unfilled_problems(doc):
    """[sentence] when the file still has empty fields, else []."""
    names = _unfilled_change_log(doc) if doc.get("schema") == "change-log/1" else _unfilled_candidate(doc)
    if not names:
        return []
    return [f"not filled in yet: set {', '.join(names)}. {HINTS[doc['schema']]}"]


def _train_run(work, field, run_id):
    """(manifest or None, problem or None) for a run id named in a file."""
    if not isinstance(run_id, str) or not ID.fullmatch(run_id):
        return None, f"{field} {run_id!r} is not a run id. Use the run id of a training run, for example the name of a file in {work / 'runs'}"
    path = work / "runs" / f"{run_id}.json"
    manifest = _read_json(path)
    if not isinstance(manifest, dict):
        return None, f"{field} {run_id}: there is no run manifest {path}. Copy the manifest of that training run into {work / 'runs'}, or fix the run id"
    if manifest.get("kind") != "train":
        return None, f"{field} {run_id}: that run is a {manifest.get('kind')} run, not a training run"
    return manifest, None


def change_log_problems(path, doc):
    work = Path(path).parent
    problems = []
    for field in ("from_run", "to_run"):
        _, problem = _train_run(work, field, doc.get(field))
        if problem:
            problems.append(problem)
    if doc.get("from_run") == doc.get("to_run"):
        problems.append(f"from_run and to_run name the same run ({doc.get('from_run')}). A change log compares two training runs")
    return problems


def _checkpoint_sha(manifest, entry):
    entries = manifest.get("train", {}).get("checkpoints") or []
    last = max((c.get("step", 0) for c in entries), default=None)
    return entry.get("adapter_sha256") or ((manifest.get("model") or {}).get("adapter_sha256") if entry.get("step") == last else None)


def candidate_problems(path, doc):
    work = Path(path).parent
    run_id, step = doc.get("run_id"), doc.get("step")
    problems = []
    manifest, problem = _train_run(work, "run_id", run_id)
    if problem:
        problems.append(problem)
    else:
        entries = (manifest.get("train") or {}).get("checkpoints") or []
        entry = next((c for c in entries if c.get("step") == step), None)
        steps = sorted(c.get("step") for c in entries if isinstance(c.get("step"), int))
        if entry is None:
            problems.append(f"step {step} is not a checkpoint of run {run_id}. Its checkpoints are at steps: {', '.join(map(str, steps)) or 'none'}")
        else:
            sha = _checkpoint_sha(manifest, entry)
            if not sha:
                problems.append(f"step {step} of run {run_id} has no checksum in the run manifest, so adapter_sha256 cannot be checked")
            elif sha != doc.get("adapter_sha256"):
                problems.append(f"adapter_sha256 is not the checksum of step {step} of run {run_id} (the manifest has {sha[:12]}..., "
                                f"the file has {str(doc.get('adapter_sha256'))[:12]}...). Copy it from the manifest")
            else:
                try:
                    tables = checkpoint_tables(work)
                except Exception:
                    tables = []
                row = next((r for t in tables if t["manifest"].get("run_id") == run_id for r in t["rows"] if r["step"] == step), None)
                if not (row and row["score"]):
                    problems.append(f"step {step} of run {run_id} is not scored: there is no validation score file in {work / 'scores'} "
                                    "for its adapter. Answer the validation incidents with ft predict --adapter, then score them with ft eval")
    _, problem = _train_run(work, "compared_with", doc.get("compared_with"))
    if problem:
        problems.append(problem)
    if doc.get("compared_with") == run_id:
        problems.append("compared_with must be the other training run, not the run you release")
    return problems
