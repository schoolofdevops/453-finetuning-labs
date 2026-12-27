"""Your three functions for module 8. Run each one from labs/ through the kit:

    uv run ft data negative --impl m8/starter/dataset.py --bundle inc-0001 --out m8/work/negative.jsonl
    uv run ft data check FILE --only duplicates --impl m8/starter/dataset.py
    uv run ft data split --impl m8/starter/dataset.py --in FILE --out-dir m8/work/v1

A record is one line of a JSONL file: record["messages"][1]["content"] is the evidence the model sees and
record["messages"][2]["content"] is the answer it should give.
"""
import hashlib
import random
import re

from ftkit.core.dataset import normalise_rules

TASK = "k8s-rca"


def ask_for_more(bundle, kept, dropped):
    """The answer for an incident whose decisive evidence has been taken out.

    `kept` and `dropped` are lists of evidence items (id, kind, captured_s, text). The model will see only the kept
    items, so the answer may cite only them.

    WRITE THIS 1: today it returns the reference diagnosis, which is right for the full evidence and wrong for this input.
    Return an answer/1 object instead: the verdict is "insufficient-evidence"; cause_code and component are None;
    evidence_ids are the IDs of the kept items; confidence is "low"; unknowns has one sentence for each dropped item
    that names its kind (for example "Missing from the evidence: logs."); next_check says what to collect.
    """
    return dict(bundle.reference["answer"])


def dedupe_key(record):
    """A fingerprint of what a record says. Two records with the same key are copies of each other.

    WRITE THIS 2: today it hashes the text exactly as it is, so two captures of one incident look different.
    Before hashing, strip what changes between captures: for each rule in normalise_rules(TASK), replace every
    match of rule["pattern"] with rule["token"], in the order the rules are listed (re.sub does it).
    """
    text = "\n".join([record["kind"], record["messages"][1]["content"], record["messages"][2]["content"]])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def grouped_split(records, group_key, fractions, seed):
    """Give whole groups to each split. Return {split name: [records]}, each record with its "split" set.

    WRITE THIS 3: today it holds out every fifth record, which divides blueprints. Do this instead, in this order,
    so that your split and the kit's agree:
      1. groups = the sorted, distinct values of record[group_key]
      2. shuffle groups with random.Random(seed)
      3. walk the splits in the order of `fractions`: each takes round(total number of groups * its fraction) groups
         from the front of what is left, and the last split takes everything that is left
      4. put each record in the split that owns its group: {**record, "split": name}, in the order the records came in
    """
    result = {name: [] for name in fractions}
    for index, record in enumerate(records):
        name = "val" if index % 5 == 3 else "train"
        result[name].append({**record, "split": name})
    return result
