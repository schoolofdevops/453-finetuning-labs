"""A side-by-side table of score files, by fault family (module 9). Reads only scores/1 documents."""
from . import KitError


def _cell(count):
    return "-" if count is None else f"{count[0]} of {count[1]}"


def _family_count(doc, family):
    entry = doc.get("by_family", {}).get(family)
    return None if entry is None else [round(entry["joint_accuracy"] * entry["n"]), entry["n"]]


def families_table(docs, labels=None):
    """Rows are fault families; one column per score file (its system, or the label given for it). Counts, not percentages: a family has few incidents."""
    if not docs:
        raise KitError("no score file to show")
    families = sorted({f for d in docs for f in d.get("by_family", {})})
    systems = [str(d.get("system", "?")) for d in docs] if labels is None else list(labels)
    width = max([len("insufficient evidence, said so")] + [len(f) for f in families]) + 2
    col = 10 if labels is None else max(10, *(len(x) + 2 for x in systems))

    def row(label, cells):
        return label.ljust(width) + "".join(c.ljust(col) for c in cells).rstrip()

    lines = [row("fault family", systems)]
    for family in families:
        lines.append(row(family, [_cell(_family_count(d, family)) for d in docs]))
    lines.append("")
    lines.append(row("all faults", [_cell(d["counts"].get("joint_accuracy")) for d in docs]))
    lines.append(row("insufficient evidence, said so", [_cell(d["counts"].get("abstention_rate")) for d in docs]))
    lines.append(row("healthy, called a fault", [_cell(d["counts"].get("healthy_false_positive_rate")) for d in docs]))
    lines.append(row("answers that passed the check", [_cell(d["counts"].get("valid_rate")) for d in docs]))
    return "\n".join(lines)


def _joint(doc):
    right, total = doc["counts"]["joint_accuracy"]
    return right, total, (right / total if total else 0.0)


def best_system(docs):
    """The score document with the most faults right (ties go to the first in the list)."""
    return max(docs, key=lambda d: _joint(d)[2])


def gap_table(docs, criterion):
    """Each system's joint accuracy and its distance to the release criterion. The criterion value is provisional."""
    if not docs:
        raise KitError("no score file to show")
    target = criterion["value"]
    lines = [f"criterion: {criterion['metric']} {criterion['op']} {target} (provisional: set before the data was reviewed)",
             "system".ljust(8) + "faults right".ljust(14) + "joint accuracy".ljust(16) + "gap to criterion"]
    for d in docs:
        right, total, rate = _joint(d)
        lines.append(str(d.get("system", "?")).ljust(8) + f"{right} of {total}".ljust(14) + f"{rate:.2f}".ljust(16) + f"{max(0.0, target - rate):.2f}")
    best = best_system(docs)
    lines.append(f"best system: {best['system']}")
    return "\n".join(lines)


def decision_problems(decision, docs, criterion):
    """Where a written decision disagrees with the scores: sentences, empty when it matches."""
    best = best_system(docs)
    right, total, rate = _joint(best)
    expected = {"best_system": best["system"], "best_joint_accuracy": round(rate, 3),
                "criterion_value": criterion["value"], "gap": round(max(0.0, criterion["value"] - rate), 3)}
    found = []
    for key, value in expected.items():
        got = decision.get(key)
        same = abs(got - value) <= 0.001 if isinstance(value, float) and isinstance(got, (int, float)) else got == value
        if not same:
            found.append(f"{key} is {got!r} but the scores give {value!r}")
    if decision.get("criteria_provisional") is not True:
        found.append("criteria_provisional must be true: the criteria values are not final")
    return found
