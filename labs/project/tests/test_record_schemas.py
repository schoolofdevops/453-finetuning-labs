"""Tests for the schemas added in module 7: record/1, redaction/1 and my-labels/1."""
import json
import unittest
from pathlib import Path

from ftkit.core.schema import load_schema, validate

TASKS = Path(__file__).resolve().parents[1] / "tasks" / "k8s-rca"


class MyLabels(unittest.TestCase):
    good = {"schema": "my-labels/1", "task": "Sort support tickets by urgency", "input": "The ticket text and the customer's plan",
            "target": "One of: urgent, normal, low", "label_source": "from-expert",
            "why_you_trust_it": "Two senior agents label each ticket and a third settles a disagreement",
            "secrets": "Customers paste API keys and card numbers into tickets; a rule for each, run before storing",
            "risk": "The agents label by the customer's tone, not by the real impact"}

    def test_a_complete_sketch_is_valid(self):
        self.assertEqual(validate(self.good, load_schema("my-labels/1")), [])

    def test_the_label_source_is_one_of_the_four(self):
        for source in ("by-construction", "by-execution", "from-records", "from-expert"):
            self.assertEqual(validate({**self.good, "label_source": source}, load_schema("my-labels/1")), [])
        problems = validate({**self.good, "label_source": "a hunch"}, load_schema("my-labels/1"))
        self.assertEqual(len(problems), 1)
        self.assertIn("label_source", problems[0])

    def test_empty_text_is_not_a_sketch(self):
        empty = {**self.good, "task": "", "risk": ""}
        self.assertEqual(len(validate(empty, load_schema("my-labels/1"))), 2)


class Record(unittest.TestCase):
    def test_extra_fields_are_refused(self):
        record = {"schema": "record/1", "record_id": "inc-0001.diagnose", "bundle_id": "inc-0001", "blueprint_id": "bp-001", "split": "train",
                  "kind": "diagnose", "messages": [{"role": r, "content": "x"} for r in ("system", "user", "assistant")],
                  "meta": {"family": "config", "case_type": "fault", "tokens_in": None, "tokens_out": None, "truncated": False,
                           "prompt_id": "contract-v1", "redacted": {}}}
        self.assertEqual(validate(record, load_schema("record/1")), [])
        self.assertTrue(validate({**record, "extra": 1}, load_schema("record/1")))
        self.assertTrue(validate({**record, "kind": "poem"}, load_schema("record/1")))


class TargetSchemas(unittest.TestCase):
    def test_classify_accepts_only_a_family_or_a_verdict(self):
        schema = json.loads((TASKS / "classify.schema.json").read_text())
        self.assertEqual(validate({"schema": "classify/1", "label": "config"}, schema), [])
        self.assertTrue(validate({"schema": "classify/1", "label": "CrashLoopBackOff"}, schema))
        self.assertTrue(validate({}, schema))

    def test_the_classify_labels_are_the_taxonomys_families_plus_two(self):
        schema = json.loads((TASKS / "classify.schema.json").read_text())
        families = [f["family"] for f in json.loads((TASKS / "taxonomy.json").read_text())["families"]]
        self.assertEqual(schema["properties"]["label"]["enum"], families + ["healthy", "insufficient-evidence"])


if __name__ == "__main__":
    unittest.main()
