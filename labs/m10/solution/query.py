"""The reference query: the decisive lines only.

Decisive lines are the error lines of the logs and the events whose reason says something failed (FailedScheduling,
FailedMount, Failed, ErrImagePull). Only when there are none do the other Warning events (probe failures, back-off)
count. Object names, timestamps and Normal events rank nothing. Every line is said once."""
import re

ERROR = re.compile(r"ERROR|Error|error|fatal|not found|not set|refused|denied|invalid|unable|cannot|OOM", re.I)


def _unique(lines):
    seen, out = set(), []
    for line in lines:
        key = re.sub(r"\d+", "N", line)
        if key not in seen:
            seen.add(key)
            out.append(line)
    return out


def make_query(items):
    decisive, others = [], []
    for item in items:
        for line in item["text"].splitlines():
            fields = line.split()
            if item["kind"] == "logs" and ERROR.search(line):
                decisive.append(" ".join(fields[2:]))                    # drop the two timestamps
            elif item["kind"] == "events" and len(fields) > 4 and fields[1] == "Warning":
                text = fields[2] + " " + " ".join(fields[4:])            # reason and message, not the object name
                (decisive if fields[2].startswith(("Failed", "Err", "OOM")) else others).append(text)
            elif item["kind"] == "describe-pod" and line.strip().startswith(("Reason:", "Message:")):
                decisive.append(line.strip())
    return "\n".join(_unique(decisive or others))
