"""Tests for ftkit.core.criteria: checking and freezing release criteria."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError, criteria

TASK = Path(__file__).resolve().parents[1] / "tasks" / "k8s-rca"


def entry(id, **changes):
    base = {"id": id, "metric": "joint_accuracy", "op": ">=", "value": 0.5, "on": "F1", "split": "test", "evaluated_in": "m15"}
    base.update(changes)
    return base


class Criteria(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "task.json").write_text(json.dumps({"criteria": "criteria.json"}))
        (self.dir / "criteria.json").write_text(json.dumps({"schema": "criteria/1", "criteria": [entry("a"), entry("b")]}))

    def write(self, entries, name="mine.json"):
        path = self.dir / name
        path.write_text(json.dumps({"schema": "criteria/1", "criteria": entries}))
        return path

    def check(self, path, **kw):
        return criteria.check(path, task_dir=self.dir, **kw)

    def test_the_schools_own_file_is_valid(self):
        result = criteria.check(TASK / "criteria.json", task_dir=TASK)
        self.assertEqual(result["problems"], [])
        self.assertGreaterEqual(len(result["criteria"]), 9)

    def test_a_valid_file_reports_its_checksum(self):
        path = self.write([entry("a"), entry("b")])
        result = self.check(path)
        self.assertEqual((result["problems"], result["sha256"]), ([], hashlib.sha256(path.read_bytes()).hexdigest()))

    def test_an_empty_threshold_is_named_by_criterion(self):
        result = self.check(self.write([entry("a", value=None), entry("b")]))
        self.assertEqual(len(result["problems"]), 1)
        self.assertRegex(result["problems"][0], r"^a: value: must be a number")

    def test_a_missing_criterion_is_named(self):
        result = self.check(self.write([entry("a")]))
        self.assertEqual(result["problems"], ["b: this criterion is required and is missing"])

    def test_a_repeated_id_is_a_problem(self):
        result = self.check(self.write([entry("a"), entry("a"), entry("b")]))
        self.assertTrue(any("more than once" in p for p in result["problems"]))

    def test_an_unknown_operator_is_a_problem(self):
        result = self.check(self.write([entry("a", op="~"), entry("b")]))
        self.assertTrue(any(p.startswith("a: op: must be one of") for p in result["problems"]))

    def test_you_may_add_a_criterion(self):
        self.assertEqual(self.check(self.write([entry("a"), entry("b"), entry("mine")]))["problems"], [])

    def test_a_file_that_is_not_json(self):
        path = self.dir / "bad.json"
        path.write_text("{oops")
        with self.assertRaisesRegex(KitError, "not valid JSON"):
            self.check(path)
        with self.assertRaisesRegex(KitError, "no such file"):
            self.check(self.dir / "none.json")

    def test_freezing_then_editing(self):
        path, lock = self.write([entry("a"), entry("b")]), self.dir / "work" / "lock.json"
        first = self.check(path, lock=lock)
        self.assertEqual((first["problems"], first["lock"]), ([], "frozen"))
        saved = json.loads(lock.read_text())
        self.assertEqual((saved["schema"], saved["sha256"], saved["ids"]), ("criteria-lock/1", first["sha256"], ["a", "b"]))
        self.assertEqual(self.check(path, lock=lock)["lock"], "unchanged")
        self.write([entry("a", value=0.9), entry("b")])
        edited = self.check(path, lock=lock)
        self.assertEqual(edited["lock"], "changed")
        self.assertTrue(any("edited after it was frozen" in p for p in edited["problems"]))

    def test_an_invalid_file_is_never_frozen(self):
        lock = self.dir / "lock.json"
        result = self.check(self.write([entry("a", value=None), entry("b")]), lock=lock)
        self.assertFalse(lock.exists())
        self.assertIsNone(result["lock"])


if __name__ == "__main__":
    unittest.main()
