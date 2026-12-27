"""Your own helper: does the Service selector match the Pod labels?

`items` is the evidence of one incident: a list of {"id": "E2", "kind": "describe-service", "text": "..."}.
Return one string. Read the lines `Selector:` (in the Service description) and `Labels:` (in the Pod description,
which can continue on the next lines) and say which selector pairs the Pod does not carry.
"""


def selector_vs_labels(items):
    # WRITE THIS
    return "not written yet"


TOOLS = {"selector_vs_labels": selector_vs_labels}
