"""Reading a training run back (module 13): the loss curve of a train log, and the checkpoints of a run joined to their scores.

Generic: nothing here knows the task beyond the four metric names the table shows. No PyTorch, no GPU.
"""
import json
import math
from pathlib import Path

from . import KitError

# The metrics the checkpoint table shows, in column order: (column title, key in scores/1 `counts`).
TABLE_METRICS = [("joint accuracy", "joint_accuracy"), ("valid answers", "valid_rate"), ("abstention", "abstention_rate"),
                 ("healthy false pos.", "healthy_false_positive_rate")]


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# --- the loss curve --------------------------------------------------------------------------------------

def curve(path):
    """The validation lines of one train log as rows, and where the run stopped on a loss that is not a number, if it did."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError):
        raise KitError(f"no such train log: {path}. Train logs are in <work>/train-logs/, for example m13/work/train-logs/*.jsonl") from None
    rows, stop, run_id = [], None, None
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KitError(f"{path} line {number} is not valid JSON: {exc.msg}. Is this a train log from ft train?") from None
        if not isinstance(entry, dict):
            continue
        run_id = run_id or entry.get("run_id")
        kind = entry.get("kind")
        if kind == "stop" and stop is None:
            stop = {"step": entry.get("step"), "reason": entry.get("reason") or "the loss is not a number"}
        elif kind == "step" and stop is None and "loss" in entry and not _finite(entry["loss"]):
            stop = {"step": entry.get("step"), "reason": "the loss is not a number"}
        elif kind == "val":
            if stop is None and not _finite(entry.get("val_loss")):
                stop = {"step": entry.get("step"), "reason": "the validation loss is not a number"}
            rows.append({"step": entry.get("step"), "train_loss": entry.get("train_loss"), "val_loss": entry.get("val_loss")})
    return {"path": str(path), "run_id": run_id, "rows": rows, "stop": stop}


def _loss(value):
    return "-" if value is None else "not a number" if not _finite(value) else f"{value:.4f}"


def lowest(rows):
    """The row with the lowest validation loss (the first one on a tie), or None."""
    usable = [r for r in rows if _finite(r.get("val_loss"))]
    return min(usable, key=lambda r: r["val_loss"]) if usable else None


def curve_lines(doc):
    best = lowest(doc["rows"])
    lines = [f"{doc['path']}" + (f" (run {doc['run_id']})" if doc["run_id"] else ""),
             f"  {'step':>6}  {'training loss':>14}  {'validation loss':>16}"]
    for row in doc["rows"]:
        mark = "  <- lowest" if row is best else ""
        lines.append(f"  {row['step']:>6}  {_loss(row['train_loss']):>14}  {_loss(row['val_loss']):>16}{mark}")
    if best:
        lines.append(f"  lowest validation loss: {best['val_loss']:.4f} at step {best['step']}")
    if doc["stop"]:
        lines.append(f"  the run stopped at step {doc['stop']['step']}: {doc['stop']['reason']}. "
                     "The weights were lost; lower the learning rate and train again")
    return lines


def curve_report(paths):
    """The lines for every log, and the number of validation lines found. Raises KitError when there is nothing to read."""
    if not paths:
        raise KitError("name at least one train log: ft train curve m13/work/train-logs/*.jsonl")
    lines, found = [], 0
    for path in paths:
        doc = curve(path)
        if lines:
            lines.append("")
        if not doc["rows"]:
            lines += [doc["path"], "  no validation lines in this log (the run had no val_records)"]
            continue
        found += len(doc["rows"])
        lines += curve_lines(doc)
    if not found:
        raise KitError("no validation lines in " + ", ".join(str(p) for p in paths) +
                       ". Train with val_records and eval_every in the config to get them")
    return lines


# --- checkpoints joined to scores ------------------------------------------------------------------------

def _train_manifests(work):
    runs = Path(work) / "runs"
    found = []
    for path in sorted(runs.glob("*.json")) if runs.is_dir() else []:
        doc = _read_json(path)
        if isinstance(doc, dict) and doc.get("kind") == "train":
            found.append((path, doc))
    return found


def _score_files(work):
    """[(run_id, scores doc, adapter checksum or None)] for every validation score file, oldest first."""
    work = Path(work)
    found = []
    for path in sorted((work / "scores").glob("*.json")) if (work / "scores").is_dir() else []:
        doc = _read_json(path)
        if not isinstance(doc, dict) or doc.get("schema") != "scores/1" or doc.get("split") != "val":
            continue
        manifest = _read_json(work / "runs" / f"{doc.get('run_id')}.json")
        sha = ((manifest or {}).get("model") or {}).get("adapter_sha256") if isinstance(manifest, dict) else None
        found.append((str(doc.get("run_id")), path, doc, sha))
    return sorted(found, key=lambda item: item[0])


def checkpoint_tables(work):
    """One table per train manifest under <work>/runs: its checkpoints, each joined to the validation score of the prediction
    run that used it.

    The join key is the adapter's checksum: the prediction run's manifest records the sha256 of the adapter it answered with
    (model.adapter_sha256) and every checkpoint entry records its own. A checkpoint entry without a checksum (a manifest from an
    earlier kit) is joined only when it is the run's last checkpoint, whose checksum the manifest records as model.adapter_sha256.
    Paths and folder names are never compared, so the files can be moved from a notebook to a laptop.
    """
    work = Path(work)
    manifests = _train_manifests(work)
    if not manifests:
        raise KitError(f"no training run manifest in {work / 'runs'}. Unzip the results of the training session into {work} "
                       "(or run the supplied-results script for this module), then run this again")
    scores = _score_files(work)
    tables = []
    for path, doc in manifests:
        entries = sorted(doc["train"]["checkpoints"], key=lambda c: c["step"])
        last = entries[-1]["step"] if entries else None
        joined = []
        for entry in entries:
            sha = entry.get("adapter_sha256") or (doc["model"].get("adapter_sha256") if entry["step"] == last else None)
            match = None
            for run_id, score_path, score, adapter in scores:  # oldest first, so the latest wins
                if sha and adapter == sha:
                    match = {"file": score_path.name, "run_id": run_id, "counts": score.get("counts", {}), "n": score.get("n")}
            joined.append({"step": entry["step"], "path": entry.get("path"), "train_loss": entry.get("train_loss"),
                           "val_loss": entry.get("val_loss"), "adapter_sha256": sha, "score": match})
        tables.append({"manifest_path": str(path), "manifest": doc, "rows": joined, "scores": scores})
    for table in tables:
        used = {r["score"]["run_id"] for r in table["rows"] if r["score"]}
        table["unjoined"] = [str(p.name) for run_id, p, _, _ in scores if run_id not in used]
    if len(tables) == 1:
        return tables
    # With several training runs a score belongs to some other run's checkpoint, not a loose end of this one.
    every = {r["score"]["run_id"] for t in tables for r in t["rows"] if r["score"]}
    for table in tables:
        table["unjoined"] = [str(p.name) for run_id, p, _, _ in scores if run_id not in every]
    return tables


def scored_steps(table):
    return [r["step"] for r in table["rows"] if r["score"]]


def _fraction(score, key):
    pair = (score["counts"] or {}).get(key)
    if isinstance(pair, list) and len(pair) == 2:
        return f"{pair[0]} of {pair[1]}"
    return "n/a"


def best_joint(table):
    """The scored row with the highest joint accuracy (the earliest on a tie), or None."""
    best = None
    for row in table["rows"]:
        pair = row["score"] and (row["score"]["counts"] or {}).get("joint_accuracy")
        if not (isinstance(pair, list) and len(pair) == 2 and pair[1]):
            continue
        if best is None or pair[0] / pair[1] > best[1]:
            best = (row, pair[0] / pair[1])
    return best[0] if best else None


def table_lines(table):
    manifest = table["manifest"]
    headers = ["step", "training loss", "validation loss"] + [title for title, _ in TABLE_METRICS]
    body = []
    for row in table["rows"]:
        cells = [str(row["step"]), _loss(row["train_loss"]), _loss(row["val_loss"])]
        cells += [_fraction(row["score"], key) for _, key in TABLE_METRICS] if row["score"] else ["not scored"] + [""] * 3
        body.append(cells)
    widths = [max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(headers)]
    lines = [f"run {manifest['run_id']} (evidence: {manifest.get('evidence')}), {len(body)} checkpoints"]
    lines.append("  " + "  ".join(h.rjust(w) for h, w in zip(headers, widths)))
    for cells in body:
        lines.append(("  " + "  ".join(c.rjust(w) for c, w in zip(cells, widths))).rstrip())
    low = lowest(table["rows"])
    if low:
        lines.append(f"lowest validation loss: step {low['step']} ({low['val_loss']:.4f})")
    best = best_joint(table)
    if best:
        lines.append(f"highest joint accuracy: step {best['step']} ({_fraction(best['score'], 'joint_accuracy')})")
    elif not scored_steps(table):
        lines.append("no checkpoint is scored yet: answer the validation incidents with ft predict --adapter, then score them with ft eval")
    if table["unjoined"]:
        lines.append(f"{len(table['unjoined'])} score file(s) could not be matched to a checkpoint of this run: "
                     + ", ".join(table["unjoined"]) + ". Each needs its prediction run manifest in runs/ next to it")
    return lines


def manifest_lines(table):
    doc = table["manifest"]
    validation = (doc.get("dataset") or {}).get("validation") or {}
    timing = doc.get("timing") or {}
    return [f"manifest: {table['manifest_path']}",
            f"model: {doc['model']['repo']} at revision {doc['model']['revision']}",
            f"training records: {doc['dataset']['dataset']}, {doc['dataset']['records']} records, sha256 {doc['dataset']['sha256']}",
            f"validation records: {validation.get('dataset', 'none')}, "
            + (f"{validation['records']} records, sha256 {validation['sha256']}" if validation else "not used in this run"),
            f"time: {timing.get('wall_s')} seconds",
            f"peak GPU memory: {timing.get('peak_memory_gb')} GB"]


# --- the pick --------------------------------------------------------------------------------------------

def pick_problems(path, doc):
    """What is wrong with a checkpoint-pick/1 file beyond its schema: not filled in yet, or a step that was never scored."""
    step, metrics, reason = doc.get("step"), doc.get("metrics"), doc.get("reason")
    missing = [name for name, value in (("step", step), ("metrics", metrics), ("reason", reason)) if value in (None, "", [])]
    if missing:
        return [f"not filled in yet: set {', '.join(missing)}. Say which checkpoint step you pick, which metrics you used to choose "
                "it, and one sentence of reason"]
    work = Path(path).parent
    try:
        scored = sorted({s for t in checkpoint_tables(work) for s in scored_steps(t)})
    except KitError:
        scored = []
    if not scored:
        return [f"names step {step}, but there is no checkpoint in {work} that was scored. Put the run manifest and the score "
                "files of the training session in this folder, then check again"]
    if step in scored:
        return []
    return [f"names step {step}, which has no score file in {work / 'scores'}. Scored steps: {', '.join(str(s) for s in scored)}. "
            "Pick one of those, or answer the validation incidents with that checkpoint (ft predict --adapter) and score it (ft eval)"]
