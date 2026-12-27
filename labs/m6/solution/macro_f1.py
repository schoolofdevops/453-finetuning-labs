"""Completed confusion matrix and macro F1."""
import json
import sys


def confusion_matrix(rows):
    matrix = {}
    for r in rows:
        counts = matrix.setdefault(r["label"], {})
        key = r["predicted"] if r["predicted"] is not None else "none"
        counts[key] = counts.get(key, 0) + 1
    return matrix


def macro_f1(rows):
    scores = []
    for label in sorted({r["label"] for r in rows}):
        hit = sum(1 for r in rows if r["label"] == label and r["predicted"] == label)
        said = sum(1 for r in rows if r["predicted"] == label)
        support = sum(1 for r in rows if r["label"] == label)
        precision = hit / said if said else 0.0
        recall = hit / support
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


if __name__ == "__main__":
    lines = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.strip()]
    for label, row in sorted(confusion_matrix(lines).items()):
        print(f"{label:<22}" + ", ".join(f"{p} {n}" for p, n in sorted(row.items())))
    print(f"macro_f1 {macro_f1(lines) * 100:.1f}%")
