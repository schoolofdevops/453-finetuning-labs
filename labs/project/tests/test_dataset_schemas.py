"""Tests for the schemas added in module 8: dataset/1, sources/1, my-data/1, reworded/1, and the task's rule files."""
import copy
import json
import unittest
from pathlib import Path

from ftkit.core.schema import load_schema, validate

TASKS = Path(__file__).resolve().parents[1] / "tasks" / "k8s-rca"
HASH = "a" * 64


def problems(value, name):
    schema = load_schema(name)
    assert schema is not None, f"there is no schema file for {name}"
    return validate(value, schema)


class Dataset(unittest.TestCase):
    good = {"schema": "dataset/1", "dataset": "practice", "task": "k8s-rca", "counts": {"train": 18, "val": 7, "test": 0},
            "sha256": {"train": HASH, "val": HASH}, "built_from": "records-flawed.jsonl", "blueprints": {"train": 9, "val": 3}}

    def test_a_dataset_document_is_valid(self):
        self.assertEqual(problems(self.good, "dataset/1"), [])

    def test_a_count_must_be_a_number_and_a_hash_must_be_a_hash(self):
        bad = copy.deepcopy(self.good)
        bad["counts"]["train"] = "many"
        bad["sha256"]["val"] = "not-a-hash"
        self.assertEqual(len(problems(bad, "dataset/1")), 2)

    def test_missing_counts_are_named(self):
        bad = {k: v for k, v in self.good.items() if k != "counts"}
        self.assertTrue(any("counts" in p for p in problems(bad, "dataset/1")))


class Sources(unittest.TestCase):
    row = {"source_id": "seed-incidents", "use": "training", "name": "Twelve recorded incidents", "url": "shared/bundles/seed",
           "licence": "CC-BY-4.0", "attribution": "The school", "checked_on": "2026-12-27", "note": None}
    good = {"schema": "sources/1", "sources": [row]}

    def test_a_register_is_valid(self):
        self.assertEqual(problems(self.good, "sources/1"), [])

    def test_use_is_one_of_the_six(self):
        for use in ("training", "retrieval", "rubric", "eval-only", "reading", "excluded"):
            doc = {"schema": "sources/1", "sources": [{**self.row, "use": use}]}
            self.assertEqual(problems(doc, "sources/1"), [])
        doc = {"schema": "sources/1", "sources": [{**self.row, "use": "fun"}]}
        self.assertEqual(len(problems(doc, "sources/1")), 1)

    def test_blank_facts_and_a_date_that_is_not_a_date_are_refused(self):
        doc = {"schema": "sources/1", "sources": [{**self.row, "licence": "", "checked_on": "yesterday"}]}
        self.assertEqual(len(problems(doc, "sources/1")), 2)

    def test_a_register_needs_at_least_one_row(self):
        self.assertTrue(problems({"schema": "sources/1", "sources": []}, "sources/1"))


class MyData(unittest.TestCase):
    good = {"schema": "my-data/1", "task": "Sort support tickets by urgency",
            "negative_cases": [{"name": "A ticket with no plan name", "what_is_missing_or_misleading": "The plan decides urgency",
                                "right_answer": "Ask which plan the customer is on"},
                               {"name": "A thank-you note", "what_is_missing_or_misleading": "It reads like an angry ticket",
                                "right_answer": "low"}],
            "changes_between_captures": "Ticket numbers and timestamps", "group_that_stays_whole": "One customer's tickets",
            "data_owner": "The support team lead", "rights": "Customers agreed to analysis, not to training",
            "teacher_model_rule": "It may reword; it may not change a label"}

    def test_a_complete_sketch_is_valid(self):
        self.assertEqual(problems(self.good, "my-data/1"), [])

    def test_two_negative_cases_at_least(self):
        bad = {**self.good, "negative_cases": self.good["negative_cases"][:1]}
        self.assertEqual(len(problems(bad, "my-data/1")), 1)

    def test_empty_text_is_not_a_sketch(self):
        bad = {**self.good, "data_owner": "", "rights": ""}
        self.assertEqual(len(problems(bad, "my-data/1")), 2)


class Reworded(unittest.TestCase):
    good = {"schema": "reworded/1", "bundle_id": "inc-0001", "model": "base",
            "original": {"unknowns": [], "next_check": "Read the log."},
            "reworded": {"unknowns": [], "next_check": "Look at the log."}}

    def test_a_reworded_file_is_valid(self):
        self.assertEqual(problems(self.good, "reworded/1"), [])

    def test_the_text_fields_must_be_there(self):
        bad = copy.deepcopy(self.good)
        del bad["reworded"]["next_check"]
        self.assertTrue(problems(bad, "reworded/1"))


class TaskRuleFiles(unittest.TestCase):
    def test_the_normalising_rules_are_valid_and_every_pattern_compiles(self):
        import re
        doc = json.loads((TASKS / "normalise.json").read_text())
        self.assertEqual(problems(doc, "normalise/1"), [])
        for rule in doc["rules"]:
            re.compile(rule["pattern"])

    def test_a_rule_without_a_token_is_refused(self):
        self.assertTrue(problems({"schema": "normalise/1", "rules": [{"name": "x", "description": "y", "pattern": "z"}]}, "normalise/1"))

    def test_the_support_rules_are_valid_and_every_pattern_compiles(self):
        import re
        doc = json.loads((TASKS / "support.json").read_text())
        self.assertEqual(problems(doc, "support/1"), [])
        for cause in doc["causes"]:
            for sign in cause["signs"]:
                re.compile(sign["pattern"])

    def test_a_cause_with_no_signs_is_refused(self):
        self.assertTrue(problems({"schema": "support/1", "causes": [{"cause_code": "a.b", "signs": []}]}, "support/1"))


if __name__ == "__main__":
    unittest.main()
