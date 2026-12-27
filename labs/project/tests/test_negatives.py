"""Tests for ftkit.core.negatives: building an ask-for-more record from a diagnosed incident."""
import json
import unittest
from pathlib import Path

from ftkit.core import KitError, negatives
from ftkit.core.dataset import load_function
from ftkit.core.records import check_record, load_bundle, task_builder

SEED = Path(__file__).resolve().parents[2] / "shared" / "bundles" / "seed"
TASK = "k8s-rca"
BUILD = Path(__file__).resolve().parents[1] / "tasks" / "k8s-rca" / "build.py"


def kit_ask():
    return load_function(BUILD, "ask_for_more")


def make(bundle_id, ask=None, drop=None):
    return negatives.negative_record(load_bundle(SEED / bundle_id), drop, ask or kit_ask(), TASK, task_builder(TASK))


class Kit(unittest.TestCase):
    def test_the_record_is_an_ask_for_more_case_without_the_decisive_items(self):
        record, problems = make("inc-0001")
        self.assertEqual(problems, [])
        self.assertEqual(record["record_id"], "inc-0001-ask.diagnose")
        self.assertEqual(record["bundle_id"], "inc-0001")
        self.assertEqual(record["blueprint_id"], "bp-001")
        self.assertEqual(record["kind"], "diagnose")
        self.assertEqual(record["meta"]["case_type"], "insufficient-evidence")
        self.assertIsNone(record["meta"]["family"])
        headers = [line.split("]")[0] for line in record["messages"][1]["content"].splitlines() if line.startswith("[E")]
        self.assertEqual(headers, ["[E1", "[E2"])

    def test_the_target_asks_for_what_is_missing(self):
        record, _ = make("inc-0001")
        target = json.loads(record["messages"][2]["content"])
        self.assertEqual(target["verdict"], "insufficient-evidence")
        self.assertIsNone(target["cause_code"])
        self.assertIsNone(target["component"])
        self.assertEqual(target["evidence_ids"], ["E1", "E2"])
        self.assertEqual(len(target["unknowns"]), 2)
        self.assertIn("logs", " ".join(target["unknowns"]))
        self.assertIn("manifest", " ".join(target["unknowns"]))

    def test_every_diagnosed_incident_gives_a_valid_ask_for_more_record(self):
        for number in (1, 3, 5, 6, 7, 8, 9, 10, 11, 12):
            record, problems = make(f"inc-{number:04d}")
            self.assertEqual(problems, [], f"inc-{number:04d}")

    def test_the_record_passes_the_same_check_as_any_other(self):
        record, _ = make("inc-0005")
        bundle = load_bundle(SEED / "inc-0005")
        kept = type("B", (), {"items": [i for i in bundle.items if i["id"] not in ("E1", "E4")]})()
        self.assertEqual(check_record(record, kept, TASK), [])

    def test_the_items_to_drop_can_be_named(self):
        record, problems = make("inc-0001", drop=["E4"])
        self.assertEqual(problems, [])
        self.assertEqual(json.loads(record["messages"][2]["content"])["evidence_ids"], ["E1", "E2", "E3"])


class Refusals(unittest.TestCase):
    def stub(self, bundle, kept, dropped):
        return dict(bundle.reference["answer"])

    def test_the_reference_diagnosis_is_refused_with_both_reasons(self):
        _, problems = make("inc-0001", ask=self.stub)
        text = "\n".join(problems)
        self.assertIn("inc-0001-ask.diagnose", text)
        self.assertIn("insufficient-evidence", text)
        self.assertIn("E3 is not in the input", text)

    def test_a_missing_item_must_be_named_in_the_unknowns(self):
        def vague(bundle, kept, dropped):
            return {"schema": "answer/1", "verdict": "insufficient-evidence", "cause_code": None, "component": None,
                    "evidence_ids": ["E1"], "confidence": "low", "unknowns": ["Not enough to say."], "next_check": "Collect more."}
        _, problems = make("inc-0001", ask=vague)
        self.assertEqual(len(problems), 2)
        self.assertIn("logs", problems[0])
        self.assertIn("manifest", problems[1])

    def test_an_answer_that_is_not_an_object_is_a_problem_not_a_crash(self):
        _, problems = make("inc-0001", ask=lambda b, k, d: "no answer")
        self.assertTrue(problems)

    def test_a_healthy_or_insufficient_bundle_has_nothing_decisive_to_remove(self):
        for bundle_id in ("inc-0002", "inc-0004"):
            with self.assertRaises(KitError) as ctx:
                make(bundle_id)
            self.assertIn("nothing decisive", str(ctx.exception))

    def test_an_unknown_item_and_dropping_everything_are_refused(self):
        with self.assertRaises(KitError):
            make("inc-0001", drop=["E9"])
        with self.assertRaises(KitError) as ctx:
            make("inc-0001", drop=["E1", "E2", "E3", "E4"])
        self.assertIn("nothing would be left", str(ctx.exception))

    def test_a_function_that_raises_is_reported_as_a_kit_error(self):
        def boom(bundle, kept, dropped):
            raise ValueError("bad")
        with self.assertRaises(KitError) as ctx:
            make("inc-0001", ask=boom)
        self.assertIn("ask_for_more() raised ValueError", str(ctx.exception))


class LoadFunction(unittest.TestCase):
    def test_a_file_without_the_function_is_named(self):
        with self.assertRaises(KitError) as ctx:
            load_function(Path(__file__), "no_such_function")
        self.assertIn("no function named no_such_function", str(ctx.exception))

    def test_a_missing_file_is_named(self):
        with self.assertRaises(KitError) as ctx:
            load_function("/no/such/file.py", "x")
        self.assertIn("not found", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
