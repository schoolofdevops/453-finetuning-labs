"""Tests for macro_f1.py. Run from labs/:  uv run python -m unittest m6/starter/test_macro_f1.py

To test another file: MACRO_F1=m6/solution/macro_f1.py uv run python -m unittest m6/starter/test_macro_f1.py
"""
import importlib.util
import os
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    path = Path(os.environ.get("MACRO_F1") or HERE / "macro_f1.py")
    spec = importlib.util.spec_from_file_location("macro_f1_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(label, predicted):
    return {"label": label, "predicted": predicted}


class MacroF1(unittest.TestCase):
    def setUp(self):
        self.m = load()

    def test_confusion_matrix_counts_expected_against_given(self):
        rows = [row("a", "a"), row("a", "a"), row("a", "b"), row("b", "b")]
        self.assertEqual(self.m.confusion_matrix(rows), {"a": {"a": 2, "b": 1}, "b": {"b": 1}})

    def test_an_answer_with_no_label_is_counted_as_none(self):
        self.assertEqual(self.m.confusion_matrix([row("a", None)]), {"a": {"none": 1}})

    def test_every_label_has_equal_weight(self):
        rows = [row("a", "a"), row("a", "a"), row("a", "a"), row("b", "a")]
        self.assertAlmostEqual(self.m.macro_f1(rows), (6 / 7 + 0) / 2,
                               msg="label a has precision 3/4 and recall 1; label b has recall 0. Average the two F1 scores.")

    def test_an_invalid_answer_is_wrong_for_its_label_only(self):
        self.assertAlmostEqual(self.m.macro_f1([row("a", "a"), row("b", None)]), 0.5)

    def test_a_perfect_run_scores_one(self):
        self.assertEqual(self.m.macro_f1([row("a", "a"), row("b", "b")]), 1.0)


if __name__ == "__main__":
    unittest.main()
