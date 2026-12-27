"""Tests for ftkit.core.bundle. Run from labs/: uv run python -m unittest discover -s project/tests"""
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core.bundle import find_bundle, render

SENTINEL = "SENTINEL-MUST-NOT-REACH-THE-MODEL"
SEED = Path(__file__).resolve().parents[2] / "shared" / "bundles" / "seed"


def make_bundle(root, items):
    """items: list of (id, kind, filename, text, captured_s)."""
    root = Path(root)
    (root / "evidence").mkdir(parents=True)
    (root / "reference").mkdir()
    (root / "teaching").mkdir()
    (root / "reference" / "answer.json").write_text(SENTINEL)
    (root / "teaching" / "explanation.md").write_text(SENTINEL)
    index = []
    for iid, kind, name, text, at in items:
        (root / "evidence" / name).write_text(text)
        index.append({"id": iid, "kind": kind, "path": name, "captured_s": at, "lines": 1})
    (root / "evidence" / "evidence.json").write_text(json.dumps({"schema": "evidence/1", "items": index}))
    return root


class Render(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_header_line_names_id_kind_and_time(self):
        b = make_bundle(Path(self.tmp.name) / "b", [("E2", "describe-pod", "E2.txt", "Name: x", 120)])
        self.assertEqual(render(b), "[E2] describe pod (captured at +120s)\nName: x")

    def test_items_come_in_id_order_not_index_order(self):
        b = make_bundle(Path(self.tmp.name) / "b", [
            ("E10", "logs", "a.txt", "ten", 1), ("E2", "events", "b.txt", "two", 1), ("E1", "events", "c.txt", "one", 1)])
        text = render(b)
        self.assertLess(text.index("[E1]"), text.index("[E2]"))
        self.assertLess(text.index("[E2]"), text.index("[E10]"))

    def test_never_reads_reference_or_teaching(self):
        b = make_bundle(Path(self.tmp.name) / "b", [("E1", "events", "E1.txt", "ok", 5)])
        self.assertNotIn(SENTINEL, render(b))

    def test_evidence_path_cannot_leave_the_evidence_folder(self):
        b = make_bundle(Path(self.tmp.name) / "b", [("E1", "events", "../reference/answer.json", "x", 5)])
        with self.assertRaises(KitError):
            render(b)

    def test_missing_evidence_index_is_a_kit_error(self):
        with self.assertRaises(KitError):
            render(Path(self.tmp.name))

    def test_seed_bundle_has_four_headers(self):
        text = render(SEED / "inc-0001")
        for n in ("E1", "E2", "E3", "E4"):
            self.assertIn(f"[{n}] ", text)
        self.assertIn("[E3] logs (captured at +120s)", text)


class FindBundle(unittest.TestCase):
    def test_id_is_looked_up_under_the_seed_folder(self):
        self.assertEqual(find_bundle("inc-0001", SEED), SEED / "inc-0001")

    def test_a_folder_path_is_used_as_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(find_bundle(tmp, SEED), Path(tmp))

    def test_unknown_bundle_is_a_kit_error(self):
        with self.assertRaises(KitError):
            find_bundle("inc-9999", SEED)


if __name__ == "__main__":
    unittest.main()


class RenderItems(unittest.TestCase):
    """render_items is the one function that turns evidence items into model input (contract section 5.2)."""

    def test_items_are_printed_in_id_order_under_a_header(self):
        from ftkit.core.bundle import render_items
        items = [{"id": "E10", "kind": "logs", "captured_s": 5, "text": "ten\n"},
                 {"id": "E2", "kind": "describe-pod", "captured_s": 120, "text": "two\n"}]
        self.assertEqual(render_items(items), "[E2] describe pod (captured at +120s)\ntwo\n\n[E10] logs (captured at +5s)\nten")

    def test_render_of_a_folder_equals_render_items_of_its_items(self):
        from ftkit.core.bundle import render_items
        from ftkit.core.bundlecheck import _items
        folder = SEED / "inc-0001"
        self.assertEqual(render(folder), render_items(_items(folder)))
