"""Compares the Service selector with the Pod labels, from the evidence items only."""
import re


def _pairs(text):
    return {pair.split("=", 1)[0]: pair.split("=", 1)[1] for pair in re.findall(r"[\w./-]+=[\w./-]+", text)}


def selector_vs_labels(items):
    selector, labels, service_id, pod_id = {}, {}, None, None
    for item in items:
        lines = item["text"].splitlines()
        for number, line in enumerate(lines):
            if item["kind"] == "describe-service" and line.startswith("Selector:"):
                selector, service_id = _pairs(line), item["id"]
            if item["kind"] == "describe-pod" and line.startswith("Labels:"):
                block = line
                for more in lines[number + 1:]:
                    if more.startswith(" ") and "=" in more:
                        block += " " + more
                    else:
                        break
                labels, pod_id = _pairs(block), item["id"]
    if not selector or not labels:
        return "no Service selector or no Pod labels among the evidence"
    missing = [f"{k}={v}" for k, v in selector.items() if labels.get(k) != v]
    if not missing:
        return f"[{service_id}] [{pod_id}] the Pod carries every pair of the selector"
    return f"[{service_id}] [{pod_id}] the Pod does not carry: " + ", ".join(missing) + "; its labels are " + ", ".join(f"{k}={v}" for k, v in labels.items())


TOOLS = {"selector_vs_labels": selector_vs_labels}
