"""Confusion matrix and macro F1 from the per-record scores. Test from labs/:

    uv run python -m unittest m6/starter/test_macro_f1.py

Run on a score file's records:

    uv run python m6/starter/macro_f1.py m6/work/scores/base-*.records.jsonl

Each row has "label" (what the case really is: a fault family, healthy or insufficient-evidence) and
"predicted" (what the answer said, or None when the answer was not valid).
"""
import json
import sys


def confusion_matrix(rows):
    """Return {label: {predicted: count}}. Use the word "none" for a row whose predicted is None."""
    raise NotImplementedError("write confusion_matrix() in m6/starter/macro_f1.py")


def macro_f1(rows):
    """Return the F1 of each label averaged with equal weight. Only labels that have cases count."""
    raise NotImplementedError("write macro_f1() in m6/starter/macro_f1.py")


if __name__ == "__main__":
    lines = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.strip()]
    for label, row in sorted(confusion_matrix(lines).items()):
        print(f"{label:<22}" + ", ".join(f"{p} {n}" for p, n in sorted(row.items())))
    print(f"macro_f1 {macro_f1(lines) * 100:.1f}%")
