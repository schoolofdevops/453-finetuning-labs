"""Builds an ask-for-more record: a diagnosed incident with its decisive evidence taken out (contract section 6).

The right answer to such an input is not a diagnosis but "the evidence is not enough", with what to collect.
Nothing here knows about a particular task: the task's builder makes the record, and a function says what the answer is.
"""
import dataclasses
import json

from . import KitError
from .records import check_record


def negative_record(bundle, dropped_ids, ask_for_more, task_id, builder, prompt_id=None):
    """Return (record, problems). The record is built from `bundle` without the items in `dropped_ids`.

    `dropped_ids` is None for the reference answer's decisive items. `ask_for_more(bundle, kept, dropped)` returns
    the answer: `kept` and `dropped` are lists of evidence items. The answer must be insufficient-evidence and its
    unknowns must name the kind of each item that is missing.
    """
    answer = bundle.reference["answer"]
    if answer.get("verdict") != "diagnosed":
        raise KitError(f"{bundle.id} is not a diagnosis (its reference verdict is {answer.get('verdict')}), so it has nothing decisive to remove")
    have = {item["id"] for item in bundle.items}
    drop = list(dropped_ids) if dropped_ids is not None else list(bundle.reference.get("decisive_ids") or [])
    for ident in drop:
        if ident not in have:
            raise KitError(f"{bundle.id} has no evidence item {ident} (it has {', '.join(sorted(have))})")
    kept = [item for item in bundle.items if item["id"] not in drop]
    dropped = [item for item in bundle.items if item["id"] in drop]
    if not dropped:
        raise KitError(f"{bundle.id}: no evidence item to remove")
    if not kept:
        raise KitError(f"{bundle.id}: nothing would be left of the evidence")
    try:
        target = ask_for_more(bundle, kept, dropped)
    except KitError:
        raise
    except Exception as exc:
        raise KitError(f"ask_for_more() raised {type(exc).__name__} for {bundle.id}: {exc}") from None
    reduced = dataclasses.replace(bundle, items=kept)
    prompt = prompt_id or "contract-v1"
    record = builder(reduced, "diagnose", prompt)
    rid = f"{bundle.id}-ask.diagnose"
    record["record_id"] = rid
    record["messages"][2]["content"] = json.dumps(target, ensure_ascii=False)
    record["meta"]["case_type"] = "insufficient-evidence"
    record["meta"]["family"] = None
    problems = check_record(record, bundle, task_id)
    if isinstance(target, dict):
        if target.get("verdict") != "insufficient-evidence":
            problems.append(f"{rid}: verdict: this input has lost its decisive evidence, so the answer must be insufficient-evidence, not {target.get('verdict')}")
        unknowns = " ".join(str(u) for u in target.get("unknowns") or []).lower()
        for item in dropped:
            kind = item["kind"].replace("-", " ")
            if kind.lower() not in unknowns:
                problems.append(f"{rid}: unknowns: does not name the missing {kind}")
    return record, problems
