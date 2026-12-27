"""Tests for the helper tools: loading by path, running on a snapshot, the read-only rules, the three supplied helpers (module 10)."""
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError, tools

LABS = Path(__file__).resolve().parents[2]
HELPERS = LABS / "project" / "tasks" / "k8s-rca" / "tools" / "helpers.py"
BUNDLE = LABS / "shared" / "bundles" / "val" / "inc-7001"


class Loading(unittest.TestCase):
    def write(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "h.py"
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_by_path_and_run(self):
        path = self.write('def shout(items):\n    return " ".join(i["id"] for i in items)\nTOOLS = {"shout": shout}\n')
        loaded = tools.load_tools(path)
        self.assertEqual(sorted(loaded), ["shout"])
        self.assertEqual(tools.run(loaded, ["shout"], [{"id": "E1", "kind": "logs", "text": "x"}]), {"shout": "E1"})

    def test_a_file_without_tools_is_an_error(self):
        with self.assertRaises(KitError):
            tools.load_tools(self.write("x = 1\n"))

    def test_unknown_tool_is_an_error(self):
        loaded = tools.load_tools(self.write('def a(items):\n    return ""\nTOOLS = {"a": a}\n'))
        with self.assertRaises(KitError):
            tools.run(loaded, ["b"], [])

    def test_a_tool_must_return_text(self):
        loaded = tools.load_tools(self.write('def a(items):\n    return 3\nTOOLS = {"a": a}\n'))
        with self.assertRaises(KitError):
            tools.run(loaded, ["a"], [])

    def test_read_only_rules(self):
        bad = self.write("import socket\nimport subprocess\nfrom urllib import request\n"
                         "def a(items):\n    return open('reference/answer.json').read() + 'teaching'\nTOOLS = {'a': a}\n")
        problems = tools.source_problems(bad)
        text = " ".join(problems)
        for word in ("socket", "subprocess", "urllib", "reference", "teaching", "open"):
            self.assertIn(word, text)
        self.assertEqual(tools.source_problems(HELPERS), [])


class Supplied(unittest.TestCase):
    def setUp(self):
        self.items = tools.snapshot(BUNDLE)
        self.loaded = tools.load_tools(HELPERS)

    def test_snapshot_reads_only_evidence(self):
        self.assertEqual([i["id"] for i in self.items], ["E1", "E2", "E3", "E4"])
        self.assertEqual(set(self.items[0]), {"id", "kind", "text"})

    def test_three_helpers(self):
        self.assertEqual(sorted(self.loaded), ["event_reasons", "find_error_lines", "pod_status"])

    def test_find_error_lines_cites_ids_and_is_bounded(self):
        out = self.loaded["find_error_lines"](self.items)
        self.assertRegex(out, r"^\[E\d\] ")
        self.assertLessEqual(len(out), 1200)

    def test_find_error_lines_puts_the_log_error_first_and_says_a_repeat_once(self):
        out = self.loaded["find_error_lines"](self.items)
        self.assertIn("LABEL_PRINTER_URL is not set", out.splitlines()[0])
        self.assertEqual(sum("Readiness probe failed" in l for l in out.splitlines()), 1)

    def test_pod_status_reads_the_describe_item(self):
        out = self.loaded["pod_status"](self.items)
        self.assertIn("[E2]", out)
        self.assertIn("Restart Count", out)

    def test_event_reasons_counts_warnings(self):
        out = self.loaded["event_reasons"](self.items)
        self.assertIn("[E1]", out)
        self.assertRegex(out, r"Warning: .*x\d")

    def test_nothing_to_report_is_said(self):
        self.assertIn("no", self.loaded["find_error_lines"]([{"id": "E1", "kind": "logs", "text": "all fine\n"}]).lower())


if __name__ == "__main__":
    unittest.main()


class OptionalHelper(unittest.TestCase):
    """The reference answer to the optional section: it matches on a mismatch and on a healthy Service."""

    def test_reference_helper_on_a_mismatch_and_on_a_match(self):
        path = LABS / "m10" / "solution" / "my_helper.py"
        self.assertEqual(tools.source_problems(path), [])
        helper = tools.load_tools(path)["selector_vs_labels"]
        bad = helper(tools.snapshot(LABS / "shared" / "bundles" / "val" / "inc-7006"))
        self.assertIn("name=tracking-api", bad)
        self.assertIn("does not carry", bad)
        nothing = helper(tools.snapshot(LABS / "shared" / "bundles" / "val" / "inc-7001"))
        self.assertIn("no Service selector", nothing)
