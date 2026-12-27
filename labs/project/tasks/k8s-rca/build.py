"""The record builder of the k8s-rca task, loaded by path (contract section 2.1).

build_record() turns one bundle into one training record of one kind. It reads only what a Bundle holds:
the evidence items and the reference answer. The four kinds teach four jobs from the same evidence:

    diagnose   name the cause, the component and the evidence (the contract's answer)
    rca        write the incident report; the input also holds the reference diagnosis (contract 12.3)
    classify   name the family of the fault, or healthy, or insufficient-evidence (built to teach, never trained)
    extract    copy the line that matters and say which item it is in (built to teach, never trained)
"""
import json
from collections import Counter

from ftkit.core.bundle import render_items
from ftkit.core.contract import load_taxonomy
from ftkit.core.records import prompt_text, redact, redaction_rules

TASK = "k8s-rca"


def dump(target):
    return json.dumps(target, ensure_ascii=False)


def report(bundle):
    """A mechanical draft of the report from the reviewer's claims: the wording is theirs, not a model's."""
    ref = bundle.reference
    answer = ref["answer"]
    claims = ref["claims"]
    captured = {item["id"]: item["captured_s"] for item in bundle.items}
    timeline = []
    for claim in claims:
        ids = sorted({e["id"] for e in claim["evidence"]}, key=lambda i: int(i[1:]))
        timeline.append({"at": f"evidence captured at +{captured[ids[0]]}s", "event": claim["claim"], "evidence_ids": ids})
    root_cause = None
    if answer["verdict"] == "diagnosed":
        titles = {m["code"]: m["title"] for f in load_taxonomy(TASK)["families"] for m in f["mechanisms"]}
        root_cause = titles[answer["cause_code"]]
    return {"schema": "rca/1", "summary": claims[0]["claim"], "timeline": timeline, "impact": claims[-1]["claim"],
            "root_cause": root_cause, "corrective_actions": [answer["next_check"]], "unknowns": answer["unknowns"],
            "evidence_ids": answer["evidence_ids"]}


def target_for(kind, bundle):
    ref = bundle.reference
    answer = ref["answer"]
    if kind == "diagnose":
        return answer
    if kind == "classify":
        return {"schema": "classify/1", "label": answer["cause_code"].split(".")[0] if answer["verdict"] == "diagnosed" else answer["verdict"]}
    if kind == "extract":
        first = ref["claims"][0]["evidence"][0]
        return {"schema": "extract/1", "component": answer["component"], "evidence_id": first["id"], "quote": first["contains"]}
    if kind == "rca":
        return report(bundle)
    raise ValueError(f"no such kind: {kind}")


def ask_for_more(bundle, kept, dropped):
    """The kit's answer for an incident whose decisive evidence is gone: no cause, what is missing, and what to collect."""
    kinds = [item["kind"].replace("-", " ") for item in dropped]
    return {"schema": "answer/1", "verdict": "insufficient-evidence", "cause_code": None, "component": None,
            "evidence_ids": [item["id"] for item in kept], "confidence": "low",
            "unknowns": [f"Missing from the evidence: {kind}." for kind in kinds],
            "next_check": f"Collect the {' and the '.join(kinds)} of the failing workload, then diagnose again."}


def build_record(bundle, kind, prompt_id):
    rules = redaction_rules(TASK)
    found, items = [], []
    for item in bundle.items:
        text, hit = redact(item["text"], rules)
        found += hit
        items.append({**item, "text": text})
    user = render_items(items)
    if kind == "rca":
        user += "\n\n[diagnosis]\n" + dump(bundle.reference["answer"])
    return {
        "schema": "record/1",
        "record_id": f"{bundle.id}.{kind}",
        "bundle_id": bundle.id,
        "blueprint_id": bundle.meta["blueprint_id"],
        "split": bundle.meta["split"],
        "kind": kind,
        "messages": [
            {"role": "system", "content": prompt_text(TASK, prompt_id)},
            {"role": "user", "content": user},
            {"role": "assistant", "content": dump(target_for(kind, bundle))},
        ],
        "meta": {"family": bundle.meta["family"], "case_type": bundle.meta["case_type"], "tokens_in": None, "tokens_out": None,
                 "truncated": False, "prompt_id": prompt_id, "redacted": dict(sorted(Counter(found).items()))},
    }
