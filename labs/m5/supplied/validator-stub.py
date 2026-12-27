"""Your validate_answer(). Test it from labs/:

    uv run python -m unittest m5/starter/test_contract.py
"""
import json
from pathlib import Path

from ftkit.core.schema import validate

SCHEMA_PATH = Path(__file__).with_name("contract.schema.json")


def validate_answer(answer, evidence_ids):
    """Return a list of problems, empty when the answer is valid."""
    raise NotImplementedError("write validate_answer() in m5/starter/validator.py")
