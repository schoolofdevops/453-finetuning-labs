"""Scores a prediction file against the reference answers of the incidents it covers (contract sections 5.7, 5.8, 7.2).

Nothing here knows the task's fields. The task's scorer.py (found through task.json) turns one answer and its
reference into per-record fields and the fields of many records into metrics. A learner's score_record can replace
the task's with `impl`.
"""
import hashlib
import importlib.util
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

from . import KitError
from . import contract as contract_mod
from .bundle import find_bundle


def _load_module(path, name, what):
    path = Path(path)
    if not path.is_file():
        raise KitError(f"{what} file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    return module


def load_task_scorer(task_dir):
    task = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    if not task.get("scorer"):
        raise KitError(f"task.json of {Path(task_dir).name} has no 'scorer' file yet")
    return _load_module(Path(task_dir) / task["scorer"], "task_scorer", "scorer")


def load_impl(path):
    module = _load_module(path, "ft_impl_scorer", "--impl")
    if not callable(getattr(module, "score_record", None)):
        raise KitError(f"{path} has no function named score_record")
    return module.score_record


def read_predictions(path):
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    records, seen = [], set()
    for number, chunk in enumerate(text.splitlines(), 1):
        if not chunk.strip():
            continue
        try:
            record = json.loads(chunk)
        except json.JSONDecodeError as exc:
            raise KitError(f"{path} line {number} is not valid JSON: {exc.msg}") from None
        if not isinstance(record, dict) or not isinstance(record.get("record_id"), str):
            raise KitError(f"{path} line {number} has no record_id")
        if record.get("kind") != "diagnose":
            raise KitError(f"{record['record_id']} has kind {record.get('kind')!r}: ft eval scores only diagnose records")
        if record["record_id"] in seen:
            raise KitError(f"{record['record_id']} appears twice in {path}")
        seen.add(record["record_id"])
        records.append(record)
    if not records:
        raise KitError(f"{path} has no records")
    return records


def _given_cause(record):
    """The cause_code of the answer exactly as the model gave it, or None.

    The reply is read again here, because `output` is empty for an answer that failed the contract check and that is
    the answer whose cause code is worth seeing. A cause code that is not text counts as none.
    """
    answer = None
    raw = record.get("raw")
    if isinstance(raw, str):
        try:
            answer = json.loads(raw)
        except json.JSONDecodeError:
            answer = None
    if not isinstance(answer, dict):
        answer = record.get("output")
    code = answer.get("cause_code") if isinstance(answer, dict) else None
    return code if isinstance(code, str) else None


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _out_dirs(pred, out_dir):
    pred = Path(pred)
    if out_dir:
        out = Path(out_dir)
        return out, out.parent / "runs"
    if pred.parent.name == "predictions":
        return pred.parent.parent / "scores", pred.parent.parent / "runs"
    raise KitError("say where to write the scores: --out DIR (the default applies only to a file in a work/predictions folder)")


def _same(values, default):
    values = {v for v in values if v}
    return values.pop() if len(values) == 1 else default


def run(pred_path, *, task_dir, seed_dir, split=None, out_dir=None, impl=None, now=None, extra_dirs=()):
    """Score the file, write the score files and a run manifest, and return the scores/1 document."""
    pred_path, task_dir = Path(pred_path), Path(task_dir)
    records = read_predictions(pred_path)
    out, runs = _out_dirs(pred_path, out_dir)
    scorer = load_task_scorer(task_dir)
    score_record = load_impl(impl) if impl else scorer.score_record
    task_id = task_dir.name
    schema, rules = contract_mod.load_schema(task_id), contract_mod.load_rules(task_id)

    rows, splits = [], []
    for record in records:
        bundle_id = record["record_id"].split(".")[0]
        folder = find_bundle(bundle_id, seed_dir, extra_dirs)
        bundle = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        if split and bundle.get("split") != split:
            raise KitError(f"{record['record_id']}: that incident is in the {bundle.get('split')} split, not {split}. "
                           "Only incidents of the split you name can be scored")
        splits.append(bundle.get("split"))
        reference = json.loads((folder / "reference" / "answer.json").read_text(encoding="utf-8"))
        answer = record.get("output") if record.get("valid") else None
        if answer is not None and contract_mod.validate_answer(answer, contract_mod.bundle_evidence_ids(folder),
                                                               schema=schema, rules=rules):
            answer = None
        try:
            row = score_record(answer, reference)
        except Exception as exc:
            raise KitError(f"score_record() raised {type(exc).__name__} on {record['record_id']}: {exc}") from None
        if not isinstance(row, dict):
            raise KitError(f"score_record() must return a dict, not {type(row).__name__}")
        missing = [f for f in scorer.FIELDS if f not in row]
        if missing:
            raise KitError(f"score_record() did not return: {', '.join(missing)}")
        ref = reference["answer"]
        row["expected_cause"] = ref.get("cause_code") if ref.get("verdict") == "diagnosed" else None
        row["predicted_cause"] = _given_cause(record)
        rows.append(row)
        row["_record"] = {"schema": "score-record/1", "record_id": record["record_id"], "bundle_id": bundle_id}

    result = scorer.aggregate(rows)
    stem = pred_path.stem
    doc = {"schema": "scores/1", "run_id": _same((r.get("run_id") for r in records), "mixed"),
           "system": _same((r.get("system") for r in records), "mixed"),
           "split": split or _same(splits, "mixed"), "n": len(rows),
           "metrics": {name: result["metrics"].get(name) for name in scorer.METRICS},
           "counts": result["counts"], "by_family": result["by_family"],
           "scorer": str(impl) if impl else "kit", "per_record": f"{stem}.records.jsonl"}
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    lines = []
    for row in rows:
        meta = row.pop("_record")
        lines.append(json.dumps({**meta, **row}))
    (out / f"{stem}.records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    moment = now or datetime.now(timezone.utc)
    run_id = f"{moment:%Y%m%dT%H%M%S}-{secrets.token_hex(2)}"
    manifest = {"schema": "run/1", "run_id": run_id, "kind": "eval", "evidence": "measured", "system": doc["system"],
                "dataset": {"split": doc["split"], "records": len(rows)},
                "source": {"file": pred_path.name, "sha256": _sha256(pred_path), "run_id": doc["run_id"]},
                "scorer": {"impl": str(impl) if impl else "kit", "sha256": _sha256(impl) if impl else None}}
    (runs / f"{run_id}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    doc["_written"] = str(out / f"{stem}.json")
    return doc


def _percent(value):
    return f"{value * 100:5.1f}%"


def format_report(doc):
    lines = [f"scorer: {'the kit' if doc['scorer'] == 'kit' else doc['scorer']}",
             f"system {doc['system']}, split {doc['split']}, {doc['n']} records, run {doc['run_id']}"]
    for name, value in doc["metrics"].items():
        if value is None:
            lines.append(f"  {name:<28}not measured")
            continue
        count = doc["counts"].get(name)
        tail = f"  ({count[0]} of {count[1]})" if count else ""
        lines.append(f"  {name:<28}{_percent(value)}{tail}")
    return "\n".join(lines)
