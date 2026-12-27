"""Checks that the decision record names the revision pinned in pins.json for the model it chose.

Run from labs/:  uv run python m3/supplied/check-decision.py [decision.json] [pins.json]
Prints "decision ok" or the problem. Exit codes: 0 ok; 1 the revision does not match;
2 a file is missing or cannot be read.
"""
import json
import sys


def load(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        print(f"error: cannot read {path}: {exc.strerror}")
    except ValueError as exc:
        print(f"error: {path} is not valid JSON: {exc}")
    return None


def main(argv):
    decision = load(argv[0] if argv else "m3/work/decision.json")
    pins = load(argv[1] if len(argv) > 1 else "pins.json")
    if decision is None or pins is None:
        return 2
    chosen = decision.get("chosen") if isinstance(decision, dict) else None
    if not isinstance(chosen, dict):
        print('error: the decision has no "chosen" section')
        return 2
    key = chosen.get("key")
    models = pins.get("models", {})
    if key not in models:
        print(f"the chosen key {key!r} is not one of: {', '.join(models)}")
        return 1
    if chosen.get("revision") != models[key]["revision"]:
        print(f"the revision for {key} does not match pins.json. Copy it from: uv run ft pins --module m3")
        return 1
    print("decision ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
