"""Three read-only helpers for the incident assistant. Each reads the evidence items it is given and returns text.

A helper never opens a file, never reaches the network and never runs a command. The kit runs it on the recorded
snapshot and puts the result in the prompt beside the evidence.
"""
import re

ERROR_WORDS = re.compile(r"Warning|Error|ERROR|Failed|FailedScheduling|BackOff|Back-off|OOMKilled|Unhealthy|"
                         r"not found|not set|refused|denied|unable|invalid|no such|cannot|CrashLoop|ImagePull|ErrImage|error|fatal")
STATUS_KEYS = ("State:", "Reason:", "Last State:", "Exit Code:", "Restart Count:", "Ready:", "Image:",
               "Node-Selectors:", "memory:", "ClaimName:", "Service Account:")
MAX_LINES = 8
MAX_WIDTH = 140


STAMPS = re.compile(r"^(\S+Z )?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ )?")


def _cut(line):
    line = " ".join(STAMPS.sub("", line.strip()).split())
    return line if len(line) <= MAX_WIDTH else line[:MAX_WIDTH - 1] + "…"


def find_error_lines(items):
    """The lines that look like an error, each with its item id: logs first, then the Pod description, then events.
    A line that repeats (the same probe failure for every Pod) is shown once. At most eight."""
    order = {"logs": 0, "describe-pod": 1}
    found, seen = [], set()
    for item in sorted(items, key=lambda i: order.get(i["kind"], 2)):
        for line in item["text"].splitlines():
            if ERROR_WORDS.search(line):
                key = re.sub(r"\d+", "N", " ".join(line.split()[-8:]))
                if key not in seen:
                    seen.add(key)
                    found.append(f"[{item['id']}] {_cut(line)}")
    if not found:
        return "no line looks like an error"
    return "\n".join(found[:MAX_LINES])


def pod_status(items):
    """The status lines of the Pod description: state, reason, exit code, restarts, image, node."""
    out = []
    for item in items:
        if item["kind"] != "describe-pod":
            continue
        for line in item["text"].splitlines():
            if line.strip().startswith(STATUS_KEYS):
                out.append(f"[{item['id']}] {_cut(line)}")
    return "\n".join(out[:10]) if out else "no Pod description among the evidence"


def event_reasons(items):
    """How many events of each reason, by type, from the events item."""
    for item in items:
        if item["kind"] != "events":
            continue
        counts = {}
        for line in item["text"].splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 3 and parts[1] in ("Normal", "Warning"):
                counts.setdefault(parts[1], {}).setdefault(parts[2], 0)
                counts[parts[1]][parts[2]] += 1
        lines = []
        for kind in ("Warning", "Normal"):
            if kind in counts:
                ranked = sorted(counts[kind].items(), key=lambda kv: (-kv[1], kv[0]))
                lines.append(f"{kind}: " + ", ".join(f"{r} x{n}" for r, n in ranked))
        return f"[{item['id']}] " + "; ".join(lines) if lines else f"[{item['id']}] no events"
    return "no events among the evidence"


TOOLS = {"find_error_lines": find_error_lines, "pod_status": pod_status, "event_reasons": event_reasons}
