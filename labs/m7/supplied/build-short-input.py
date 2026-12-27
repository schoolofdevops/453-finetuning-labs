"""Your build_record(). Build records from labs/ with it:

    uv run ft data build --impl m7/starter/build.py --bundle inc-0001 --out m7/work/my-inc-0001.jsonl

It is called once for each bundle and kind. `bundle` holds bundle.id, bundle.meta (bundle.json), bundle.items
(the evidence items: id, kind, captured_s, text) and bundle.reference (reference/answer.json). Nothing else.
"""
import json
import re
from collections import Counter

from ftkit.core.bundle import render_items
from ftkit.core.contract import load_taxonomy
from ftkit.core.records import prompt_text, redaction_rules

TASK = "k8s-rca"


def dump(target):
    return json.dumps(target, ensure_ascii=False)


def select_items(bundle):
    """The evidence items that go into the input.

    WRITE THIS 2: today it keeps only the events and the logs, to keep the input short.
    """
    return [item for item in bundle.items if item["kind"] in ("events", "logs")]


def redact_text(text, rules):
    """Replace each secret-looking value with [REDACTED:<kind>]. Return the new text and the kinds replaced, one per value.

    A rule's pattern has a group called "secret": that part of a match is the value. Keep the rest of the match.
    """
    found = []
    for rule in rules:
        def swap(match, kind=rule["kind"]):
            # WRITE THIS 3: replace only the part of the match called "secret", and add the kind to `found`.
            # A value that is already a marker is left alone, so that redacting twice changes nothing more.
            if match.group("secret").startswith("[REDACTED:"):
                return match.group(0)
            found.append(kind)
            start, end = match.span("secret")
            offset = match.start()
            return match.group(0)[: start - offset] + f"[REDACTED:{kind}]" + match.group(0)[end - offset:]
        text = re.sub(rule["pattern"], swap, text)
    return text, found


def report(bundle):
    """Given: a draft of the incident report from the reviewer's claims. The wording is the reviewer's, not a model's."""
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
    """The answer the model is trained to give, for each kind of record."""
    ref = bundle.reference
    answer = ref["answer"]
    if kind == "diagnose":
        return answer
    if kind == "rca":
        return report(bundle)
    if kind == "classify":
        # WRITE THIS 4a: {"schema": "classify/1", "label": ...}. The label is the family: the part of the
        # cause code before the dot. When the verdict is not "diagnosed", the label is the verdict.
        label = answer["cause_code"].split(".")[0] if answer["verdict"] == "diagnosed" else answer["verdict"]
        return {"schema": "classify/1", "label": label}
    if kind == "extract":
        # WRITE THIS 4b: {"schema": "extract/1", "component": ..., "evidence_id": ..., "quote": ...}.
        # Take the component from the answer, and the first quotation of the first claim as the key line.
        first = ref["claims"][0]["evidence"][0]
        return {"schema": "extract/1", "component": answer["component"], "evidence_id": first["id"], "quote": first["contains"]}
    raise ValueError(f"no such kind: {kind}")


def build_record(bundle, kind, prompt_id):
    rules = redaction_rules(TASK)
    found, items = [], []
    for item in select_items(bundle):
        text, hit = redact_text(item["text"], rules)
        found += hit
        items.append({**item, "text": text})
    user = render_items(items)
    if kind == "rca":
        user += "\n\n[diagnosis]\n" + dump(bundle.reference["answer"])

    # WRITE THIS 1: the three messages of the record, in this order: the system message (the task's prompt,
    # prompt_text(TASK, prompt_id)), the user message (`user`) and the assistant message (the target, as text: dump(target_for(kind, bundle))).
    messages = [
        {"role": "system", "content": prompt_text(TASK, prompt_id)},
        {"role": "user", "content": user},
        {"role": "assistant", "content": dump(target_for(kind, bundle))},
    ]

    return {
        "schema": "record/1",
        "record_id": f"{bundle.id}.{kind}",
        "bundle_id": bundle.id,
        "blueprint_id": bundle.meta["blueprint_id"],
        "split": bundle.meta["split"],
        "kind": kind,
        "messages": messages,
        "meta": {"family": bundle.meta["family"], "case_type": bundle.meta["case_type"], "tokens_in": None, "tokens_out": None,
                 "truncated": False, "prompt_id": prompt_id, "redacted": dict(sorted(Counter(found).items()))},
    }
