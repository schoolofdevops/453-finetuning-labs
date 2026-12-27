"""Your score_record(). Test it from labs/:

    uv run python -m unittest m6/starter/test_scorer.py

Score a prediction file with it:

    uv run ft eval --pred m6/work/predictions/trap-*.jsonl --impl m6/starter/scorer.py
"""
import json


def same_component(given, wanted):
    """True when two components are the same: the kind without regard to case, the name and namespace exactly."""
    if not isinstance(given, dict) or not isinstance(wanted, dict):
        return False
    return (str(given.get("kind", "")).lower() == str(wanted.get("kind", "")).lower()
            and given.get("name") == wanted.get("name") and given.get("namespace") == wanted.get("namespace"))


def score_record(answer, reference):
    """Score one answer. `answer` is a valid answer, or None when the model gave no valid one.

    `reference` is the expert's file: reference["answer"], reference["acceptable"] (a list of
    {"cause_code", "component"} pairs that are also right), reference["decisive_ids"] and
    reference["supporting_ids"].
    """
    ref = reference["answer"]
    expected = ref["verdict"]
    valid = isinstance(answer, dict)
    verdict = answer["verdict"] if valid else None

    # WRITE THIS 1: the joint score. Today it looks for words anywhere in the answer's text.
    text = json.dumps(answer).lower() if valid else ""
    cause_ok = component_ok = joint_ok = None
    if expected == "diagnosed":
        cause_ok = ref["cause_code"] in text
        component_ok = ref["component"]["name"] in text
        joint_ok = cause_ok and component_ok

    # WRITE THIS 2: evidence precision and recall, each between 0 and 1.
    evidence_precision = 0.0
    evidence_recall = 0.0

    # WRITE THIS 3: abstained (for a case that calls for it) and false_positive (for a healthy case).
    abstained = None
    false_positive = None

    # Given: the rest of the fields that the metrics need.
    correct = joint_ok if expected == "diagnosed" else (valid and verdict == expected)
    if valid and verdict == "diagnosed" and answer["cause_code"]:
        predicted = answer["cause_code"].split(".")[0]
    else:
        predicted = verdict
    return {"valid": valid, "expected": expected, "verdict": verdict, "cause_ok": cause_ok, "component_ok": component_ok,
            "joint_ok": joint_ok, "evidence_precision": evidence_precision, "evidence_recall": evidence_recall,
            "abstained": abstained, "false_positive": false_positive, "correct": correct,
            "confident": valid and answer["confidence"] == "high",
            "label": ref["cause_code"].split(".")[0] if expected == "diagnosed" else expected,
            "predicted": predicted}
