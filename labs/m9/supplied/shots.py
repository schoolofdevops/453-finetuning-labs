"""Writes a copy of a prompt that keeps only the first N worked examples (optional section of module 9).

    uv run python m9/supplied/shots.py PROMPT.md N OUT.md [--extra EXAMPLE.md]

N may be larger than the examples in PROMPT.md when --extra gives one more example block (the file `ft prompt example` printed).
Nothing else in the prompt changes, so a difference in score is a difference in the number of examples.
"""
import re
import sys
from pathlib import Path


def main(argv):
    extra = None
    if "--extra" in argv:
        at = argv.index("--extra")
        extra = Path(argv[at + 1]).read_text(encoding="utf-8").strip()
        argv = argv[:at] + argv[at + 2:]
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    source, n, out = Path(argv[0]), int(argv[1]), Path(argv[2])
    text = source.read_text(encoding="utf-8")
    head, _, tail = text.partition("Worked examples.")
    blocks = [b.strip() for b in re.split(r"(?m)^(?=Example \(from )", tail) if b.strip().startswith("Example (from")]
    if extra:
        blocks.append(extra)
    if n > len(blocks):
        print(f"error: {n} examples asked for, {len(blocks)} available", file=sys.stderr)
        return 2
    intro = ("Worked examples. Each shows the lines that matter from one earlier incident and the reviewed answer. "
             "The incident you are asked about follows them.\n\n")
    body = (intro + "\n\n".join(blocks[:n]) + "\n") if n else ""
    out.write_text(head.rstrip() + "\n\n" + body if body else head.rstrip() + "\n", encoding="utf-8")
    print(f"wrote {out} with {n} worked example(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
