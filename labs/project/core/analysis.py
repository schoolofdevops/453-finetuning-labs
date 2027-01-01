"""Reading results back for error analysis (module 14): which answers are wrong and in what way, what a change fixed or broke.

Generic: the labels are the task's cause codes, read from its taxonomy. Nothing here needs a GPU or a server.
"""
import json
from pathlib import Path

from . import KitError
from . import contract as contract_mod

TASK_ID = "k8s-rca"
VERDICT_LABELS = ["healthy", "insufficient-evidence"]

# The error types, in column order. A wrong record gets the first type below that fits it:
#   invalid answer   the answer failed the contract check (whatever else is true)
#   missed           a fault was expected and the answer said healthy or insufficient evidence
#   wrong cause      a fault was expected, the answer named a fault, and the cause is not an accepted one
#   wrong component  the cause is right and the component is not the right one for it
#   false alarm      healthy or insufficient evidence was expected and the answer named a fault
#   wrong verdict    healthy and insufficient evidence were mixed up
ERROR_TYPES = ["wrong cause", "wrong component", "invalid answer", "missed", "false alarm", "wrong verdict"]


def cause_codes(task_id=TASK_ID):
    return contract_mod.cause_codes(contract_mod.load_taxonomy(task_id)["families"])


def label_order(codes):
    """Sort key for labels: the task's cause codes in taxonomy order, then healthy, insufficient-evidence, then anything else."""
    order = list(codes) + VERDICT_LABELS
    return lambda label: (order.index(label), "") if label in order else (len(order), str(label))


def error_type(record):
    """None for a right record, else the one error type of a wrong record."""
    if record.get("correct"):
        return None
    if not record.get("valid"):
        return "invalid answer"
    expected, verdict = record.get("expected"), record.get("verdict")
    if expected == "diagnosed":
        if verdict != "diagnosed":
            return "missed"
        if not record.get("cause_ok"):
            return "wrong cause"
        return "wrong component"
    if verdict == "diagnosed":
        return "false alarm"
    return "wrong verdict"


def label_of(record):
    """The expected label of a score record: the cause code of a fault, else the expected verdict."""
    if record.get("expected") == "diagnosed":
        return record.get("expected_cause") or "diagnosed"
    return record.get("expected") or "unknown"


def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def load_score_records(score_path):
    """(scores doc, list of score-record lines). Raises KitError when the record file is missing, or has no cause codes."""
    score_path = Path(score_path)
    doc = _read_json(score_path, "score file")
    if not isinstance(doc, dict) or doc.get("schema") != "scores/1" or not isinstance(doc.get("per_record"), str):
        raise KitError(f"{score_path} is not a score file written by ft eval. Name the .json file that ft eval wrote under scores/")
    path = score_path.parent / doc["per_record"]
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise KitError(f"{path} is missing. It is written beside the score file by ft eval; copy it too, or run ft eval again") from None
    records, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KitError(f"{path} line {number} is not valid JSON: {exc.msg}") from None
        if not isinstance(value, dict) or not isinstance(value.get("record_id"), str):
            raise KitError(f"{path} line {number} has no record_id")
        if value["record_id"] in seen:
            raise KitError(f"{path} lists {value['record_id']} twice")
        seen.add(value["record_id"])
        records.append(value)
    if not records:
        raise KitError(f"{path} has no records")
    if any("expected_cause" not in r or "predicted_cause" not in r for r in records):
        raise KitError(f"{path} has no cause codes: it was written by an older ft eval. Run ft eval again on the prediction file")
    return doc, records


# --- ft report errors -------------------------------------------------------------------------------------

def errors_report(score_path, codes=None):
    codes = cause_codes() if codes is None else codes
    doc, records = load_score_records(score_path)
    rows = {}
    for record in records:
        row = rows.setdefault(label_of(record), {"label": label_of(record), "cases": 0, "right": 0, "errors": {t: 0 for t in ERROR_TYPES},
                                                 "record_ids": [], "predicted": {}})
        row["cases"] += 1
        kind = error_type(record)
        if kind is None:
            row["right"] += 1
            continue
        row["errors"][kind] += 1
        row["record_ids"].append(record["record_id"])
        given = record.get("predicted_cause")
        row["predicted"][given] = row["predicted"].get(given, 0) + 1
    order = label_order(codes)
    ordered = [rows[k] for k in sorted(rows, key=order)]
    buckets = [(row["label"], kind, n) for row in ordered for kind, n in row["errors"].items() if n]
    wrong = sum(len(r["record_ids"]) for r in ordered)
    largest, worst = None, None
    if buckets:
        top = max(n for _, _, n in buckets)
        first = next(b for b in buckets if b[2] == top)
        largest = {"label": first[0], "error_type": first[1], "count": top, "tie": sum(1 for b in buckets if b[2] == top) > 1,
                   "tied_with": sum(1 for b in buckets if b[2] == top) - 1}
        row = next(r for r in ordered if r["label"] == first[0])
        given = sorted(row["predicted"].items(), key=lambda kv: (-kv[1], kv[0] is None, kv[0] or ""))
        worst = {"label": row["label"], "record_ids": row["record_ids"],
                 "predicted": [{"code": code, "count": n, "in_list": code in codes if code is not None else None} for code, n in given]}
    return {"score_file": str(score_path), "system": doc.get("system"), "run_id": doc.get("run_id"), "records": len(records),
            "wrong": wrong,
            "rows": [{k: r[k] for k in ("label", "cases", "right", "errors")} for r in ordered],
            "largest": largest, "worst_row": worst}


def errors_lines(doc):
    lines = [f"{doc['score_file']}: system {doc['system']}, run {doc['run_id']}, {doc['records']} records, {doc['wrong']} wrong"]
    headers = ["expected", "cases", "right"] + ERROR_TYPES
    body = [[r["label"], str(r["cases"]), str(r["right"])] + [str(r["errors"][t]) for t in ERROR_TYPES] for r in doc["rows"]]
    widths = [max(len(h), *(len(row[i]) for row in body)) for i, h in enumerate(headers)]
    lines.append("  ".join(h.ljust(w) if i == 0 else h.rjust(w) for i, (h, w) in enumerate(zip(headers, widths))).rstrip())
    for row in body:
        lines.append("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))).rstrip())
    if not doc["largest"]:
        lines.append("no wrong answers: every record is right")
        return lines
    big, worst = doc["largest"], doc["worst_row"]
    tie = (f" (tie with {_noun(big['tied_with'], 'other bucket')}; the first in label order is shown)" if big["tie"] else "")
    lines.append(f"largest bucket: {big['label']}, {big['error_type']}, {big['count']}{tie}")
    lines.append(f"wrong records of {worst['label']}: " + ", ".join(worst["record_ids"]))
    lines.append(f"cause codes the answers for {worst['label']} gave:")
    for item in worst["predicted"]:
        if item["code"] is None:
            lines.append(f"  no cause code  {item['count']}")
        else:
            lines.append(f"  {item['code']}{'' if item['in_list'] else ' (not in the list)'}  {item['count']}")
    return lines


# --- ft report changes ------------------------------------------------------------------------------------

def changes_report(before_path, after_path, codes=None):
    codes = cause_codes() if codes is None else codes
    before_doc, before = load_score_records(before_path)
    after_doc, after = load_score_records(after_path)
    b, a = {r["record_id"]: r for r in before}, {r["record_id"]: r for r in after}
    only_before, only_after = [i for i in b if i not in a], [i for i in a if i not in b]
    if only_before or only_after:
        parts = []
        if only_before:
            parts.append(f"only in the before file: {', '.join(only_before[:5])}{' and more' if len(only_before) > 5 else ''}")
        if only_after:
            parts.append(f"only in the after file: {', '.join(only_after[:5])}{' and more' if len(only_after) > 5 else ''}")
        raise KitError("the two score files do not cover the same incidents (" + "; ".join(parts) +
                       "). Score the same split with both runs, then compare again")
    fixed, broken, wrong_both, right_both = [], [], [], 0
    labels = {}
    for rid in b:
        was, now = bool(b[rid].get("correct")), bool(a[rid].get("correct"))
        row = labels.setdefault(label_of(b[rid]), {"label": label_of(b[rid]), "cases": 0, "before": 0, "after": 0, "fixed": 0, "broken": 0})
        row["cases"] += 1
        row["before"] += was
        row["after"] += now
        if not was and now:
            fixed.append(rid)
            row["fixed"] += 1
        elif was and not now:
            broken.append(rid)
            row["broken"] += 1
        elif was:
            right_both += 1
        else:
            wrong_both.append(rid)
    order = label_order(codes)
    changed = [labels[k] for k in sorted(labels, key=order) if labels[k]["fixed"] or labels[k]["broken"]]
    return {"before": {"file": str(before_path), "system": before_doc.get("system"), "run_id": before_doc.get("run_id")},
            "after": {"file": str(after_path), "system": after_doc.get("system"), "run_id": after_doc.get("run_id")},
            "records": len(b), "fixed": fixed, "broken": broken, "still_wrong": wrong_both, "still_right": right_both, "labels": changed}


def changes_lines(doc):
    def side(name, d):
        return f"{name}: {d['file']} (system {d['system']}, run {d['run_id']})"

    def group(title, ids):
        return [f"{title}: {len(ids)}"] + ([f"  {', '.join(ids)}"] if ids else [])

    lines = [side("before", doc["before"]), side("after", doc["after"]), f"{doc['records']} incidents in both"]
    lines += group("fixed (wrong before, right after)", doc["fixed"])
    lines += group("broken (right before, wrong after)", doc["broken"])
    lines += group("still wrong", doc["still_wrong"])
    lines.append(f"still right: {doc['still_right']}")
    if not doc["labels"]:
        lines.append("no label changed")
        return lines
    lines.append("labels that changed (right answers, before -> after):")
    width = max(len(r["label"]) for r in doc["labels"])
    for r in doc["labels"]:
        lines.append(f"  {r['label'].ljust(width)}  {r['before']} of {r['cases']} -> {r['after']} of {r['cases']}"
                     f"  ({r['fixed']} fixed, {r['broken']} broken)")
    return lines


# --- the reference answer of a training record: ft data count, ft data sample -------------------------------

def reference_label(record):
    """The label of a training record's reference answer: its cause code, or healthy / insufficient-evidence.

    None for a record of another kind than diagnose (its answer has other fields); "unreadable" when the answer cannot be read.
    """
    if record.get("kind") != "diagnose":
        return None
    messages = record.get("messages")
    answer = None
    for message in reversed(messages if isinstance(messages, list) else []):
        if isinstance(message, dict) and message.get("role") == "assistant" and isinstance(message.get("content"), str):
            try:
                answer = json.loads(message["content"])
            except json.JSONDecodeError:
                answer = None
            break
    if not isinstance(answer, dict) or not isinstance(answer.get("verdict"), str):
        return "unreadable"
    if answer["verdict"] == "diagnosed":
        code = answer.get("cause_code")
        return code if isinstance(code, str) and code else "unreadable"
    return answer["verdict"]


def count_labels(records, codes=None):
    codes = cause_codes() if codes is None else codes
    counts = {}
    other = unreadable = 0
    for record in records:
        label = reference_label(record)
        if label is None:
            other += 1
        elif label == "unreadable":
            unreadable += 1
        else:
            counts[label] = counts.get(label, 0) + 1
    labels = list(codes) + VERDICT_LABELS + sorted(k for k in counts if k not in codes and k not in VERDICT_LABELS)
    rows = [{"label": k, "count": counts.get(k, 0), "in_list": k in codes or k in VERDICT_LABELS} for k in labels]
    return {"records": len(records), "rows": rows, "other_kinds": other, "unreadable": unreadable,
            "missing": [c for c in codes if not counts.get(c)]}


def _noun(n, word):
    return f"{n} {word if n == 1 else word + 's'}"


def count_lines(path, doc):
    lines = [f"{path}: {_noun(doc['records'], 'record')}"]
    if doc["other_kinds"]:
        lines.append(f"  ({_noun(doc['other_kinds'], 'record')} of another kind, not counted)")
    if doc["unreadable"]:
        lines.append(f"  ({_noun(doc['unreadable'], 'record')} whose answer could not be read, not counted)")
    names = [r["label"] + ("" if r["in_list"] else " (not in the list)") for r in doc["rows"]]
    width = max(len(n) for n in names)
    for name, row in zip(names, doc["rows"]):
        lines.append(f"  {name.ljust(width)}  {row['count']:>4}")
    if doc["missing"]:
        lines.append("no record for these cause codes: " + ", ".join(doc["missing"]))
    else:
        lines.append("every cause code has at least one record")
    return lines


def sample_records(records, fraction, seed, codes=None):
    """A stratified subset: per label round(fraction * count) records (at least 1), in the original order.

    Half rounds up, so 2.5 records become 3. The records of a label are chosen with a shuffle seeded by `seed`.
    Returns (kept records, {label: (before, after)}).
    """
    import random
    codes = cause_codes() if codes is None else codes
    groups = {}
    for index, record in enumerate(records):
        label = reference_label(record) or f"kind {record.get('kind')}"
        groups.setdefault(label, []).append(index)
    order = label_order(codes)
    rng = random.Random(seed)
    keep, table = set(), {}
    for label in sorted(groups, key=order):
        indexes = list(groups[label])
        take = min(len(indexes), max(1, int(fraction * len(indexes) + 0.5)))
        rng.shuffle(indexes)
        keep.update(indexes[:take])
        table[label] = (len(indexes), take)
    return [r for i, r in enumerate(records) if i in keep], table


# --- ft train diff ----------------------------------------------------------------------------------------

NOT_SET = "(not set)"


def read_train_config(path):
    from .schema import load_schema, validate
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"config not found: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None
    problems = validate(doc, load_schema("train-config/1")) if isinstance(doc, dict) else ["it must hold one JSON object"]
    if problems:
        raise KitError(f"{path} is not a valid train-config/1 file: " + "; ".join(problems))
    return doc


def _flatten(value, prefix=""):
    flat = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict):
            flat.update(_flatten(item, name + "."))
        else:
            flat[name] = item
    return flat


def config_diff(a, b):
    """[(key, value in a, value in b)] for every key that differs; NOT_SET stands for a key one config does not have."""
    fa, fb = _flatten(a), _flatten(b)
    keys = list(fa) + [k for k in fb if k not in fa]
    return [(k, fa.get(k, NOT_SET), fb.get(k, NOT_SET)) for k in keys if fa.get(k, NOT_SET) != fb.get(k, NOT_SET)
            or (k in fa) != (k in fb)]


def _show(value):
    return value if isinstance(value, str) else json.dumps(value)


def diff_lines(a, b, expect=None):
    """(lines, exit code). `expect` is a list of key names, or None."""
    diffs = config_diff(a, b)
    out_line = next((d for d in diffs if d[0] == "out"), None)
    keys = [d for d in diffs if d[0] != "out"]
    lines = [f"{k}: {_show(x)} -> {_show(y)}" for k, x, y in keys]
    if out_line:
        lines.append(f"out: {_show(out_line[1])} -> {_show(out_line[2])} (the run folder; not counted)")
    else:
        lines.append(f"out: {_show(a.get('out'))} (same run folder in both files: the second run would write over the first)")
    code = 0
    if expect is not None:
        wanted = {e for e in expect if e and e != "out"}
        found = {k for k, _, _ in keys}
        extra, absent = sorted(found - wanted), sorted(wanted - found)
        if extra or absent:
            code = 1
            parts = []
            if extra:
                parts.append("these also differ: " + ", ".join(extra))
            if absent:
                parts.append("these did not differ: " + ", ".join(absent))
            lines.append("not what you expected to change (" + (", ".join(sorted(wanted)) or "nothing") + "): " + "; ".join(parts))
        else:
            lines.append(f"as expected: only {', '.join(sorted(wanted))} {'differs' if len(wanted) == 1 else 'differ'}" if wanted
                         else "as expected: nothing differs")
    n = len(keys)
    lines.append(f"{n} {'setting differs' if n == 1 else 'settings differ'}")
    return lines, code
