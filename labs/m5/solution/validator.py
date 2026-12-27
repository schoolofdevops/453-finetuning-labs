"""Your validate_answer(): the schema, the evidence rule and the rules that link fields.

Run the tests from labs/:

    uv run python -m unittest m5/starter/test_contract.py
"""
import json
from pathlib import Path

from ftkit.core.schema import validate

SCHEMA_PATH = Path(__file__).with_name("contract.schema.json")


def validate_answer(answer, evidence_ids):
    """Return a list of problems, empty when the answer is valid."""
    schema = json.loads(SCHEMA_PATH.read_text())
    problems = validate(answer, schema)
    if not isinstance(answer, dict):
        return problems
    for cited in answer.get("evidence_ids", []):
        if isinstance(cited, str) and cited not in evidence_ids:
            have = ", ".join(sorted(evidence_ids))
            problems.append(f"evidence_ids: {cited} is not in this bundle (it has {have})")
    verdict = answer.get("verdict")
    if verdict == "diagnosed":
        if answer.get("cause_code") is None:
            problems.append("cause_code: is needed when the verdict is diagnosed")
        if answer.get("component") is None:
            problems.append("component: is needed when the verdict is diagnosed")
    if verdict in ("healthy", "insufficient-evidence"):
        if answer.get("cause_code") is not None:
            problems.append(f"cause_code: must be null when the verdict is {verdict}")
        if answer.get("component") is not None:
            problems.append(f"component: must be null when the verdict is {verdict}")
    if verdict == "insufficient-evidence" and not answer.get("unknowns"):
        problems.append("unknowns: needs at least one entry when the verdict is insufficient-evidence")
    return problems
