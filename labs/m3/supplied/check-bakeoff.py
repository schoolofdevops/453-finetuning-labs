"""Checks that the three bake-off files exist, each with four lines naming its own model.

It never looks at the answers. Run from labs/:  uv run python m3/supplied/check-bakeoff.py [folder]
Prints "bakeoff ok" or the problem. Exit codes: 0 ok; 1 a file is incomplete or names another model;
2 a file is missing or cannot be read.
"""
import json
import sys
from pathlib import Path

KEYS = ["base", "base-small", "base-alt"]


def main(argv):
    folder = Path(argv[0] if argv else "m3/work")
    for key in KEYS:
        path = folder / f"bakeoff-{key}.jsonl"
        if not path.is_file():
            print(f"error: {path} is missing. Run: uv run python m3/starter/bakeoff.py {key}")
            return 2
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError) as exc:
            print(f"error: cannot read {path}: {exc}")
            return 2
        if len(rows) != 4:
            print(f"{path} has {len(rows)} lines, not 4. Run the bake-off for {key} again.")
            return 1
        if any(not isinstance(row, dict) or row.get("model_key") != key for row in rows):
            print(f"{path} holds answers from another model. Run the bake-off for {key} again.")
            return 1
    print("bakeoff ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
