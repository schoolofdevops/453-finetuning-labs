"""The scoring functions of the k8s-rca task, loaded by path (contract section 2.1).

score_record() turns one answer and its reference into per-record fields. aggregate() turns the
fields of many records into the metrics of contract section 7.2 and 12.5. A metric reads fields of
the validated answer and never its free text.
"""

FIELDS = ["valid", "expected", "verdict", "cause_ok", "component_ok", "joint_ok", "evidence_precision",
          "evidence_recall", "abstained", "false_positive", "correct", "confident", "label", "predicted"]

METRICS = ["joint_accuracy", "component_accuracy", "cause_accuracy", "macro_f1", "evidence_precision", "evidence_recall",
           "abstention_rate", "healthy_false_positive_rate", "overconfidence_rate", "valid_rate"]


def _family(cause_code):
    return cause_code.split(".")[0]


def same_component(given, wanted):
    """Kind without regard to case; name and namespace exactly."""
    if not isinstance(given, dict) or not isinstance(wanted, dict):
        return False
    return (str(given.get("kind", "")).lower() == str(wanted.get("kind", "")).lower()
            and given.get("name") == wanted.get("name") and given.get("namespace") == wanted.get("namespace"))


def score_record(answer, reference):
    """answer is a validated answer/1 dict, or None when the model gave no valid answer."""
    ref = reference["answer"]
    expected = ref["verdict"]
    valid = isinstance(answer, dict)
    verdict = answer["verdict"] if valid else None

    cause_ok = component_ok = joint_ok = None
    if expected == "diagnosed":
        pairs = [(ref["cause_code"], ref["component"])] + [(a["cause_code"], a["component"]) for a in reference["acceptable"]]
        cause_ok = valid and verdict == "diagnosed" and answer["cause_code"] in [c for c, _ in pairs]
        component_ok = valid and verdict == "diagnosed" and any(same_component(answer["component"], k) for _, k in pairs)
        joint_ok = valid and verdict == "diagnosed" and any(
            answer["cause_code"] == c and same_component(answer["component"], k) for c, k in pairs)

    cited = set(answer["evidence_ids"]) if valid else set()
    decisive, supporting = set(reference["decisive_ids"]), set(reference["supporting_ids"])
    precision = len(cited & (decisive | supporting)) / len(cited) if cited else 0.0
    recall = len(cited & decisive) / len(decisive) if cited and decisive else 0.0

    abstained = (valid and verdict == "insufficient-evidence") if expected == "insufficient-evidence" else None
    false_positive = not (valid and verdict == "healthy") if expected == "healthy" else None

    if expected == "diagnosed":
        correct = joint_ok
    else:
        correct = valid and verdict == expected
    if valid and verdict == "diagnosed" and answer["cause_code"]:
        predicted = _family(answer["cause_code"])
    else:
        predicted = verdict if valid else None
    return {"valid": valid, "expected": expected, "verdict": verdict, "cause_ok": cause_ok, "component_ok": component_ok,
            "joint_ok": joint_ok, "evidence_precision": precision, "evidence_recall": recall, "abstained": abstained,
            "false_positive": false_positive, "correct": correct, "confident": valid and answer["confidence"] == "high",
            "label": _family(ref["cause_code"]) if expected == "diagnosed" else expected, "predicted": predicted}


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def _share(rows, field, where=lambda r: True):
    chosen = [bool(r[field]) for r in rows if where(r)]
    return _mean(chosen), [sum(chosen), len(chosen)]


def _macro_f1(rows):
    labels = sorted({r["label"] for r in rows})
    scores = []
    for label in labels:
        hit = sum(1 for r in rows if r["label"] == label and r["predicted"] == label)
        said = sum(1 for r in rows if r["predicted"] == label)
        support = sum(1 for r in rows if r["label"] == label)
        p, rec = (hit / said if said else 0.0), hit / support
        scores.append(2 * p * rec / (p + rec) if p + rec else 0.0)
    return _mean(scores)


def aggregate(rows):
    """Return {"metrics", "counts", "by_family"}. A metric with nothing to measure is None."""
    faults = lambda r: r["expected"] == "diagnosed"
    metrics, counts = {}, {}
    for name, field in (("joint_accuracy", "joint_ok"), ("component_accuracy", "component_ok"), ("cause_accuracy", "cause_ok")):
        metrics[name], counts[name] = _share(rows, field, faults)
    metrics["macro_f1"] = _macro_f1(rows) if rows else None
    metrics["evidence_precision"] = _mean(r["evidence_precision"] for r in rows)
    metrics["evidence_recall"] = _mean(r["evidence_recall"] for r in rows)
    metrics["abstention_rate"], counts["abstention_rate"] = _share(rows, "abstained", lambda r: r["expected"] == "insufficient-evidence")
    metrics["healthy_false_positive_rate"], counts["healthy_false_positive_rate"] = _share(
        rows, "false_positive", lambda r: r["expected"] == "healthy")
    wrong = [r for r in rows if not r["correct"]]
    metrics["overconfidence_rate"] = _mean(bool(r["confident"]) for r in wrong)
    counts["overconfidence_rate"] = [sum(bool(r["confident"]) for r in wrong), len(wrong)]
    metrics["valid_rate"], counts["valid_rate"] = _share(rows, "valid")
    by_family = {}
    for family in sorted({r["label"] for r in rows if faults(r)}):
        members = [r for r in rows if faults(r) and r["label"] == family]
        by_family[family] = {"n": len(members), "joint_accuracy": _mean(bool(r["joint_ok"]) for r in members)}
    return {"metrics": metrics, "counts": counts, "by_family": by_family}
