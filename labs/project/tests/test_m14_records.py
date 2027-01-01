"""Module 14, feature 1: `ft eval` writes the expected and the predicted cause code into each score-record/1 line."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_evaluate import Base, line, reference_answer  # noqa: E402

from ftkit.core.schema import load_schema, validate  # noqa: E402


class CauseCodes(Base):
    def records(self, lines):
        path = self.predictions(lines)
        self.run_eval(path)
        text = (self.work / "scores" / f"{path.stem}.records.jsonl").read_text()
        return {json.loads(x)["record_id"]: json.loads(x) for x in text.splitlines()}

    def test_a_perfect_run_has_the_reference_cause_as_expected_and_as_predicted(self):
        rows = self.records(self.perfect())
        self.assertEqual(rows["inc-0001.diagnose"]["expected_cause"], "config.missing-env-var")
        self.assertEqual(rows["inc-0001.diagnose"]["predicted_cause"], "config.missing-env-var")
        self.assertEqual(rows["inc-0012.diagnose"]["expected_cause"], "config.wrong-command")

    def test_healthy_and_insufficient_cases_have_no_expected_cause(self):
        rows = self.records(self.perfect())
        for rid in ("inc-0002.diagnose", "inc-0004.diagnose"):
            self.assertIn("expected_cause", rows[rid])
            self.assertIsNone(rows[rid]["expected_cause"])
            self.assertIsNone(rows[rid]["predicted_cause"])

    def test_a_cause_code_outside_the_list_is_kept_as_given(self):
        answer = {**reference_answer(1), "cause_code": "config.made-up"}
        rows = self.records([line(1, answer, valid=False)])
        self.assertFalse(rows["inc-0001.diagnose"]["valid"])
        self.assertEqual(rows["inc-0001.diagnose"]["predicted_cause"], "config.made-up")
        self.assertEqual(rows["inc-0001.diagnose"]["expected_cause"], "config.missing-env-var")

    def test_a_reply_that_is_not_json_has_no_predicted_cause(self):
        bad = line(1, reference_answer(1), valid=False)
        bad["raw"] = "I think the config is wrong"
        rows = self.records([bad])
        self.assertIsNone(rows["inc-0001.diagnose"]["predicted_cause"])

    def test_a_cause_code_that_is_not_text_has_no_predicted_cause(self):
        bad = line(1, {**reference_answer(1), "cause_code": 7}, valid=False)
        rows = self.records([bad])
        self.assertIsNone(rows["inc-0001.diagnose"]["predicted_cause"])

    def test_a_valid_answer_without_a_raw_text_still_gives_its_cause(self):
        row = line(1, reference_answer(1))
        row["raw"] = None
        rows = self.records([row])
        self.assertEqual(rows["inc-0001.diagnose"]["predicted_cause"], "config.missing-env-var")


class ScoreRecordSchema(Base):
    def test_new_lines_fit_the_schema(self):
        path = self.predictions(self.perfect())
        self.run_eval(path)
        schema = load_schema("score-record/1")
        self.assertIsNotNone(schema)
        for text in (self.work / "scores" / f"{path.stem}.records.jsonl").read_text().splitlines():
            self.assertEqual(validate(json.loads(text), schema), [])

    def test_a_line_from_before_the_new_fields_still_fits(self):
        old = {"schema": "score-record/1", "record_id": "inc-7001.diagnose", "bundle_id": "inc-7001", "valid": True,
               "expected": "diagnosed", "verdict": "diagnosed", "cause_ok": True, "component_ok": True, "joint_ok": True,
               "evidence_precision": 1.0, "evidence_recall": 1.0, "abstained": None, "false_positive": None,
               "correct": True, "confident": True, "label": "config", "predicted": "config"}
        self.assertEqual(validate(old, load_schema("score-record/1")), [])

    def test_a_cause_that_is_a_number_is_refused(self):
        bad = {"schema": "score-record/1", "record_id": "a", "bundle_id": "a", "expected_cause": 3, "predicted_cause": None}
        self.assertTrue(validate(bad, load_schema("score-record/1")))


if __name__ == "__main__":
    unittest.main()
