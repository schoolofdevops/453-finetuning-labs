"""Tests for ftkit.core.promptcheck: worked examples built from a bundle, and the check that a prompt holds no
validation case (module 9)."""
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core import promptcheck as pc

LONG_A = "Warning  Failed  kubelet  Error: secret tracking-api-credentials not found in namespace quayside"
LONG_B = "Warning  Failed  kubelet  Error: secret label-printer-token not found in namespace quayside-val"
SHARED = "Normal   Scheduled  default-scheduler  Successfully assigned the pod to the single node"


def make(root, bundle_id, blueprint, split, e1, e2, answer=None):
    folder = Path(root) / bundle_id
    (folder / "evidence").mkdir(parents=True)
    (folder / "reference").mkdir()
    (folder / "bundle.json").write_text(json.dumps({"bundle_id": bundle_id, "blueprint_id": blueprint, "split": split}))
    (folder / "evidence" / "E1-events.txt").write_text(e1)
    (folder / "evidence" / "E2-logs.txt").write_text(e2)
    index = [{"id": "E1", "kind": "events", "path": "E1-events.txt", "captured_s": 90, "lines": 1},
             {"id": "E2", "kind": "logs", "path": "E2-logs.txt", "captured_s": 90, "lines": 1}]
    (folder / "evidence" / "evidence.json").write_text(json.dumps({"schema": "evidence/1", "items": index}))
    answer = answer or {"schema": "answer/1", "verdict": "diagnosed", "cause_code": "config.missing-env-var",
                        "evidence_ids": ["E2"]}
    (folder / "reference" / "answer.json").write_text(json.dumps({"answer": answer}))
    return folder


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "seed"
        self.val = self.root / "val"
        make(self.train, "inc-0001", "bp-001", "train", SHARED + "\nshort\n", LONG_A + "\n")
        make(self.train, "inc-0002", "bp-002", "train", SHARED + "\n", "starting\n")
        make(self.val, "inc-7001", "bp-v01", "val", SHARED + "\n", LONG_B + "\n")

    def check(self, text):
        return pc.check_prompt(text, training=pc.load_set([self.train]), protected=pc.load_set([self.val]))


class ExampleBlock(Fixture):
    def test_block_has_header_excerpt_and_the_reviewed_answer(self):
        block = pc.example_block(self.train / "inc-0001", ["E2"], None)
        self.assertTrue(block.startswith("Example (from inc-0001)\nEvidence (excerpt):\n[E2] logs (captured at +90s)\n"))
        self.assertIn(LONG_A, block)
        self.assertTrue(block.rstrip().endswith('"evidence_ids": ["E2"]}'))

    def test_match_keeps_only_the_lines_that_match(self):
        block = pc.example_block(self.train / "inc-0001", ["E1", "E2"], "short|secret")
        self.assertIn("short", block)
        self.assertNotIn("Scheduled", block)

    def test_answer_citing_an_item_not_in_the_excerpt_is_refused(self):
        with self.assertRaises(KitError) as ctx:
            pc.example_block(self.train / "inc-0001", ["E1"], None)
        self.assertIn("E2", str(ctx.exception))

    def test_match_with_no_line_is_refused(self):
        with self.assertRaises(KitError):
            pc.example_block(self.train / "inc-0001", ["E2"], "zzzz-nothing")

    def test_unknown_item_is_refused(self):
        with self.assertRaises(KitError):
            pc.example_block(self.train / "inc-0001", ["E9"], None)


class CheckPrompt(Fixture):
    def test_clean_prompt_lists_its_examples(self):
        text = "Rules.\n\n" + pc.example_block(self.train / "inc-0001", ["E2"], None) + "\n\n" + \
            pc.example_block(self.train / "inc-0002", ["E1", "E2"], None)
        result = self.check(text)
        self.assertEqual(result["problems"], [])
        self.assertEqual(result["examples"], ["inc-0001", "inc-0002"])

    def test_validation_incident_as_an_example_is_named(self):
        text = "Example (from inc-7001)\n" + LONG_B + "\n"
        problems = " ".join(self.check(text)["problems"])
        self.assertIn("inc-7001", problems)

    def test_line_copied_from_validation_evidence_is_caught_without_the_id(self):
        problems = self.check("Example (from inc-0001)\n" + LONG_B + "\n")["problems"]
        self.assertTrue(any("evidence line" in p and "inc-7001" in p for p in problems), problems)

    def test_line_shared_with_training_evidence_is_not_a_leak(self):
        result = self.check("Example (from inc-0001)\n" + SHARED + "\n")
        self.assertEqual(result["problems"], [])

    def test_blueprint_id_alone_is_caught(self):
        self.assertTrue(any("bp-v01" in p for p in self.check("Example (from inc-0001)\nsee bp-v01\n")["problems"]))

    def test_example_not_in_the_training_side_is_named(self):
        problems = self.check("Example (from inc-0099)\n")["problems"]
        self.assertTrue(any("inc-0099" in p for p in problems))

    def test_placeholder_left_in_is_named(self):
        self.assertTrue(any("WRITE THIS" in p for p in self.check("Example (from inc-0001)\nWRITE THIS\n")["problems"]))

    def test_no_examples_is_a_problem(self):
        self.assertTrue(any("no worked example" in p for p in self.check("Just rules.\n")["problems"]))


if __name__ == "__main__":
    unittest.main()
