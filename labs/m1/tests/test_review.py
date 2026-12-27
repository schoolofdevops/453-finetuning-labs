"""Tests for labs/m1/review.py. Run from labs/: uv run python -m unittest discover -s m1/tests"""
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

M1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M1))

import review  # noqa: E402

REFERENCE = json.loads((M1 / "supplied" / "reference.json").read_text(encoding="utf-8"))
SOLUTION = json.loads((M1 / "solution" / "decisions.json").read_text(encoding="utf-8"))
STARTER = json.loads((M1 / "starter" / "decisions.json").read_text(encoding="utf-8"))
TASK_SOLUTION = json.loads((M1 / "solution" / "my-task.json").read_text(encoding="utf-8"))
TASK_STARTER = json.loads((M1 / "starter" / "my-task.json").read_text(encoding="utf-8"))


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = review.main(list(args))
    return code, out.getvalue(), err.getvalue()


def status_of(rows, rid):
    return next(r for r in rows if r["id"] == rid)["status"]


class ReviewDecisions(unittest.TestCase):
    def test_solution_is_accepted_with_exit_0(self):
        rows, code = review.review_decisions(SOLUTION, REFERENCE)
        self.assertEqual(code, 0)
        self.assertEqual([r["status"] for r in rows], ["accepted"] * 6)

    def test_starter_reports_reconsider_and_undecided_with_exit_1(self):
        rows, code = review.review_decisions(STARTER, REFERENCE)
        self.assertEqual(code, 1)
        self.assertEqual(status_of(rows, "R1"), "reconsider")
        self.assertEqual([r["status"] for r in rows[1:]], ["undecided"] * 5)

    def test_wrong_fix_gets_its_own_hint_and_never_the_answer(self):
        rows, _ = review.review_decisions(STARTER, REFERENCE)
        r1 = rows[0]
        self.assertIn("every quarter", r1["note"])
        self.assertNotIn("retrieval", r1["note"].lower())

    def test_wrong_fix_without_a_specific_hint_gets_the_default_hint(self):
        doc = copy.deepcopy(SOLUTION)
        doc["decisions"][0]["fix"] = "classifier"
        rows, code = review.review_decisions(doc, REFERENCE)
        self.assertEqual(code, 1)
        self.assertEqual(rows[0]["note"], REFERENCE["default_hints"]["classifier"])

    def test_defensible_alternative_passes_with_a_note(self):
        doc = copy.deepcopy(SOLUTION)
        doc["decisions"][2]["fix"] = "fine-tuning"
        rows, code = review.review_decisions(doc, REFERENCE)
        self.assertEqual(code, 0)
        self.assertEqual(status_of(rows, "R3"), "accepted with a note")
        self.assertIn("five fixed labels", rows[2]["note"])

    def test_decision_without_a_reason_is_not_accepted(self):
        doc = copy.deepcopy(SOLUTION)
        doc["decisions"][1]["reason"] = "live data"
        rows, code = review.review_decisions(doc, REFERENCE)
        self.assertEqual(code, 1)
        self.assertEqual(status_of(rows, "R2"), "needs a reason")

    def test_unknown_fix_is_an_input_error(self):
        doc = copy.deepcopy(SOLUTION)
        doc["decisions"][0]["fix"] = "rag"
        with self.assertRaises(review.InputError) as ctx:
            review.review_decisions(doc, REFERENCE)
        self.assertIn("R1", str(ctx.exception))
        self.assertIn("retrieval", str(ctx.exception))

    def test_missing_requirement_is_an_input_error(self):
        doc = copy.deepcopy(SOLUTION)
        doc["decisions"].pop()
        with self.assertRaises(review.InputError) as ctx:
            review.review_decisions(doc, REFERENCE)
        self.assertIn("R6", str(ctx.exception))

    def test_duplicate_requirement_is_an_input_error(self):
        doc = copy.deepcopy(SOLUTION)
        doc["decisions"][5]["id"] = "R1"
        with self.assertRaises(review.InputError):
            review.review_decisions(doc, REFERENCE)


class ReviewTask(unittest.TestCase):
    def test_filled_statement_is_complete_with_exit_0(self):
        rows, advice, code = review.review_task(TASK_SOLUTION)
        self.assertEqual(code, 0)
        self.assertTrue(all(r["status"] == "filled" for r in rows))
        self.assertIn("behaviour", advice)

    def test_starter_lists_every_field_as_not_filled_with_exit_1(self):
        rows, advice, code = review.review_task(TASK_STARTER)
        self.assertEqual(code, 1)
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(r["status"] == "not filled" for r in rows))
        self.assertIsNone(advice)

    def test_too_short_field_is_named(self):
        doc = dict(TASK_SOLUTION, why_prompting_is_not_enough="it is bad")
        rows, _, code = review.review_task(doc)
        self.assertEqual(code, 1)
        self.assertEqual(status_of_field(rows, "why_prompting_is_not_enough"), "too short")

    def test_each_gap_has_its_own_advice(self):
        seen = set()
        for gap in ("behaviour", "facts", "both", "unsure"):
            _, advice, code = review.review_task(dict(TASK_SOLUTION, gap=gap))
            self.assertEqual(code, 0)
            seen.add(advice)
        self.assertEqual(len(seen), 4)

    def test_facts_gap_advises_against_fine_tuning_first(self):
        _, advice, _ = review.review_task(dict(TASK_SOLUTION, gap="facts"))
        self.assertIn("retrieval", advice)

    def test_unknown_gap_is_not_filled(self):
        rows, _, code = review.review_task(dict(TASK_SOLUTION, gap="quality"))
        self.assertEqual(code, 1)
        self.assertEqual(status_of_field(rows, "gap"), "not one of: behaviour, facts, both, unsure")

    def test_missing_field_is_an_input_error(self):
        doc = dict(TASK_SOLUTION)
        del doc["task"]
        with self.assertRaises(review.InputError):
            review.review_task(doc)


def status_of_field(rows, field):
    return next(r for r in rows if r["field"] == field)["status"]


class CommandLine(unittest.TestCase):
    def test_solution_exits_0_and_prints_reference_reasons(self):
        code, out, _ = run_cli(str(M1 / "solution" / "decisions.json"))
        self.assertEqual(code, 0)
        self.assertIn("6 of 6 accepted", out)
        self.assertIn("Reference reason:", out)

    def test_starter_exits_1_and_holds_back_reference_reasons(self):
        code, out, _ = run_cli(str(M1 / "starter" / "decisions.json"))
        self.assertEqual(code, 1)
        self.assertIn("0 of 6 accepted", out)
        self.assertNotIn("Reference reason:", out)

    def test_dispatches_on_the_schema_field(self):
        code, out, _ = run_cli(str(M1 / "solution" / "my-task.json"))
        self.assertEqual(code, 0)
        self.assertIn("Complete", out)

    def test_missing_file_exits_2(self):
        code, out, err = run_cli(str(M1 / "work" / "no-such-file.json"))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("no such file", err)

    def test_invalid_json_exits_2_and_names_the_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "decisions.json"
            p.write_text('{\n  "schema": "decisions/1",\n}\n', encoding="utf-8")
            code, _, err = run_cli(str(p))
        self.assertEqual(code, 2)
        self.assertIn("not valid JSON", err)
        self.assertIn("line 3", err)

    def test_unknown_schema_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text('{"schema": "answer/1"}', encoding="utf-8")
            code, _, err = run_cli(str(p))
        self.assertEqual(code, 2)
        self.assertIn("decisions/1", err)

    def test_no_argument_exits_2(self):
        code, _, err = run_cli()
        self.assertEqual(code, 2)
        self.assertIn("usage", err)


if __name__ == "__main__":
    unittest.main()
