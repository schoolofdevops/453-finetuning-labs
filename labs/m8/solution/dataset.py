"""The completed functions for module 8."""
import hashlib
import random
import re

from ftkit.core.dataset import normalise_rules

TASK = "k8s-rca"


def ask_for_more(bundle, kept, dropped):
    kinds = [item["kind"].replace("-", " ") for item in dropped]
    return {"schema": "answer/1", "verdict": "insufficient-evidence", "cause_code": None, "component": None,
            "evidence_ids": [item["id"] for item in kept], "confidence": "low",
            "unknowns": [f"Missing from the evidence: {kind}." for kind in kinds],
            "next_check": f"Collect the {' and the '.join(kinds)} of the failing workload, then diagnose again."}


def dedupe_key(record):
    text = "\n".join([record["kind"], record["messages"][1]["content"], record["messages"][2]["content"]])
    for rule in normalise_rules(TASK):
        text = re.sub(rule["pattern"], rule["token"], text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def grouped_split(records, group_key, fractions, seed):
    groups = sorted({record[group_key] for record in records})
    random.Random(seed).shuffle(groups)
    names = list(fractions)
    total = len(groups)
    owner = {}
    for index, name in enumerate(names):
        take = len(groups) if index == len(names) - 1 else round(total * fractions[name])
        for group in groups[:take]:
            owner[group] = name
        groups = groups[take:]
    result = {name: [] for name in names}
    for record in records:
        name = owner[record[group_key]]
        result[name].append({**record, "split": name})
    return result
