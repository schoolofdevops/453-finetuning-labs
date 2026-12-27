"""Tests for your output contract: the schema file and validate_answer().

Run from labs/:

    uv run python -m unittest m5/starter/test_contract.py

To run only the schema tests, or only the validator tests:

    uv run python -m unittest m5/starter/test_contract.py -k SchemaTests
    uv run python -m unittest m5/starter/test_contract.py -k ValidatorTests

By default the tests use contract.schema.json and validator.py beside this file. To test other
files, set CONTRACT_SCHEMA and VALIDATOR:

    CONTRACT_SCHEMA=m5/solution/contract.schema.json VALIDATOR=m5/solution/validator.py \\
        uv run python -m unittest m5/starter/test_contract.py
"""
import copy
import importlib.util
import json
import os
import unittest
from pathlib import Path

from ftkit.core.schema import validate

HERE = Path(__file__).resolve().parent
SEED = HERE.parents[1] / "shared" / "bundles" / "seed"
INCIDENTS = ["inc-0001", "inc-0002", "inc-0003", "inc-0004"]


def schema_path():
    return Path(os.environ.get("CONTRACT_SCHEMA") or HERE / "contract.schema.json")


def load_validator():
    path = Path(os.environ.get("VALIDATOR") or HERE / "validator.py")
    spec = importlib.util.spec_from_file_location("validator_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_answer(incident):
    text = (SEED / incident / "reference" / "answer.json").read_text(encoding="utf-8")
    return json.loads(text)["answer"]


def evidence_ids(incident):
    text = (SEED / incident / "evidence" / "evidence.json").read_text(encoding="utf-8")
    return {item["id"] for item in json.loads(text)["items"]}


def with_changes(**changes):
    answer = copy.deepcopy(reference_answer("inc-0001"))
    answer.update(changes)
    return answer


class SchemaTests(unittest.TestCase):
    """Only the schema file is under test here."""

    def setUp(self):
        self.schema = json.loads(schema_path().read_text(encoding="utf-8"))

    def problems(self, answer):
        return validate(answer, self.schema)

    def test_reference_answers_pass_the_schema(self):
        for incident in INCIDENTS:
            with self.subTest(incident=incident):
                self.assertEqual(self.problems(reference_answer(incident)), [],
                                 f"the schema rejects the correct answer to {incident}. Read the problem above: "
                                 "check the three parts of contract.schema.json marked WRITE THIS.")

    def test_unknown_verdict_fails(self):
        self.assertNotEqual(self.problems(with_changes(verdict="broken")), [],
                            'a verdict of "broken" was accepted. The verdict enum must list only: '
                            "diagnosed, healthy, insufficient-evidence.")

    def test_symptom_is_not_a_cause_code(self):
        self.assertNotEqual(self.problems(with_changes(cause_code="CrashLoopBackOff")), [],
                            'a cause_code of "CrashLoopBackOff" was accepted. The cause_code enum must list '
                            "the ten codes from taxonomy.json, and null.")

    def test_bad_evidence_id_fails(self):
        self.assertNotEqual(self.problems(with_changes(evidence_ids=["three"])), [],
                            'an evidence ID of "three" was accepted. The pattern must accept only IDs '
                            "such as E3: the letter E and then digits.")

    def test_extra_field_fails(self):
        self.assertNotEqual(self.problems(with_changes(severity="high")), [],
                            "an answer with an extra field was accepted. Set additionalProperties to false.")

    def test_missing_next_check_fails(self):
        answer = reference_answer("inc-0001")
        del answer["next_check"]
        self.assertNotEqual(self.problems(answer), [],
                            "an answer with no next_check was accepted. List next_check under required.")


class ValidatorTests(unittest.TestCase):
    """validate_answer(answer, evidence_ids) is under test here."""

    @classmethod
    def setUpClass(cls):
        cls.validate_answer = staticmethod(load_validator().validate_answer)

    def check(self, answer, ids=None):
        return self.validate_answer(answer, ids if ids is not None else evidence_ids("inc-0001"))

    def test_reference_answers_are_valid(self):
        for incident in INCIDENTS:
            with self.subTest(incident=incident):
                self.assertEqual(self.validate_answer(reference_answer(incident), evidence_ids(incident)), [],
                                 f"validate_answer() rejects the correct answer to {incident}.")

    def test_cited_evidence_must_exist(self):
        problems = self.check(with_changes(evidence_ids=["E3", "E9"]))
        self.assertTrue(any("E9" in p for p in problems),
                        "an answer that cites E9 was accepted, but this bundle has no E9. "
                        "Add a check that every ID in evidence_ids is in evidence_ids (the argument).")

    def test_healthy_has_no_cause_code(self):
        self.assertNotEqual(self.check(with_changes(verdict="healthy")), [],
                            'an answer with verdict "healthy" and a cause_code was accepted. '
                            "With healthy, cause_code and component must both be null.")

    def test_diagnosed_needs_a_cause_code(self):
        self.assertNotEqual(self.check(with_changes(cause_code=None)), [],
                            'an answer with verdict "diagnosed" and a null cause_code was accepted. '
                            "With diagnosed, cause_code and component must both be set.")

    def test_insufficient_evidence_says_what_is_missing(self):
        answer = with_changes(verdict="insufficient-evidence", cause_code=None, component=None, unknowns=[])
        self.assertNotEqual(self.check(answer), [],
                            'an answer with verdict "insufficient-evidence" and no unknowns was accepted. '
                            "It must list at least one thing the evidence does not show.")

    def test_malformed_answer_still_returns_schema_problems(self):
        problems = self.check(with_changes(verdict="broken", confidence="certain"))
        self.assertGreaterEqual(len(problems), 2,
                                "a badly formed answer must still return the schema's problems. "
                                "Return them together with your own: do not stop at the first.")


if __name__ == "__main__":
    unittest.main()
