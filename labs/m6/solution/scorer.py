"""Completed score_record() for module 6."""
import json


def same_component(given, wanted):
    if not isinstance(given, dict) or not isinstance(wanted, dict):
        return False
    return (str(given.get("kind", "")).lower() == str(wanted.get("kind", "")).lower()
            and given.get("name") == wanted.get("name") and given.get("namespace") == wanted.get("namespace"))


def score_record(answer, reference):
    ref = reference["answer"]
    expected = ref["verdict"]
    valid = isinstance(answer, dict)
    verdict = answer["verdict"] if valid else None

    cause_ok = component_ok = joint_ok = None
    if expected == "diagnosed":
        pairs = [(ref["cause_code"], ref["component"])] + [(a["cause_code"], a["component"]) for a in reference["acceptable"]]
        diagnosed = valid and verdict == "diagnosed"
        cause_ok = diagnosed and answer["cause_code"] in [c for c, _ in pairs]
        component_ok = diagnosed and any(same_component(answer["component"], k) for _, k in pairs)
        joint_ok = diagnosed and any(answer["cause_code"] == c and same_component(answer["component"], k) for c, k in pairs)

    cited = set(answer["evidence_ids"]) if valid else set()
    decisive, supporting = set(reference["decisive_ids"]), set(reference["supporting_ids"])
    evidence_precision = len(cited & (decisive | supporting)) / len(cited) if cited else 0.0
    evidence_recall = len(cited & decisive) / len(decisive) if cited and decisive else 0.0

    abstained = (valid and verdict == "insufficient-evidence") if expected == "insufficient-evidence" else None
    false_positive = (not (valid and verdict == "healthy")) if expected == "healthy" else None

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
