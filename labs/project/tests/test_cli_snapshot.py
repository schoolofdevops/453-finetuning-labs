"""Tests for `ft data snapshot`: dataset.json for record files that are already split, without reshuffling."""
import json
import tempfile
import unittest
from pathlib import Path

from test_cli_dataset import run, write


def rec(rid, bp, split):
    return {"record_id": rid, "blueprint_id": bp, "split": split, "meta": {"blueprint_id": bp}}


class Snapshot(unittest.TestCase):
    def test_counts_are_honest_and_there_is_no_test_hash(self):
        d = Path(tempfile.mkdtemp())
        rows = [rec("r1", "bp-a", "val"), rec("r2", "bp-a", "val"), rec("r3", "bp-b", "val")]
        write(d / "val.jsonl", rows)
        before = (d / "val.jsonl").read_text()
        code, out, err = run("data", "snapshot", "--dir", str(d), "--name", "pilot")
        self.assertEqual(code, 0, out + err)
        doc = json.loads((d / "dataset.json").read_text())
        self.assertEqual(doc["counts"], {"train": 0, "val": 3, "test": 0})
        self.assertEqual(doc["blueprints"]["val"], 2)
        self.assertEqual(set(doc["sha256"]), {"train", "val"})
        self.assertEqual((d / "val.jsonl").read_text(), before)

    def test_missing_directory_is_an_error(self):
        code, _, err = run("data", "snapshot", "--dir", "/nonexistent-ft-dir")
        self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
