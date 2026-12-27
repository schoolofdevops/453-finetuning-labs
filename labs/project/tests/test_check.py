"""Tests for ftkit.core.check."""
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core.check import check_dir, default_dirs


class Check(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_valid_json_and_jsonl_pass_and_text_is_ignored(self):
        (self.dir / "a.json").write_text('{"schema": "run/1"}')
        (self.dir / "b.jsonl").write_text('{"schema": "demo/1"}\n\n{"schema": "demo/1"}\n')
        (self.dir / "notes.txt").write_text("not json at all")
        count, problems = check_dir(self.dir)
        self.assertEqual((count, problems), (2, []))

    def test_missing_schema_is_reported(self):
        (self.dir / "a.json").write_text('{"x": 1}')
        count, problems = check_dir(self.dir)
        self.assertEqual(count, 1)
        self.assertIn('"schema"', problems[0])
        self.assertIn("a.json", problems[0])

    def test_broken_json_is_reported_with_line_for_jsonl(self):
        (self.dir / "b.jsonl").write_text('{"schema": "p/1"}\n{oops\n')
        _, problems = check_dir(self.dir)
        self.assertEqual(len(problems), 1)
        self.assertIn("line 2", problems[0])

    def test_nested_folders_are_checked(self):
        (self.dir / "runs").mkdir()
        (self.dir / "runs" / "r.json").write_text("{}")
        self.assertEqual(check_dir(self.dir)[0], 1)

    def test_empty_folder_is_fine(self):
        self.assertEqual(check_dir(self.dir), (0, []))

    def test_missing_folder_is_a_kit_error(self):
        with self.assertRaises(KitError):
            check_dir(self.dir / "nope")

    def test_default_dirs_are_module_work_folders(self):
        (self.dir / "m2" / "work").mkdir(parents=True)
        (self.dir / "m10" / "work").mkdir(parents=True)
        (self.dir / "m3").mkdir()
        self.assertEqual([p.parent.name for p in default_dirs(self.dir)], ["m2", "m10"])


if __name__ == "__main__":
    unittest.main()
