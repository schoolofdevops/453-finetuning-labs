"""Tests for review.py. Run from labs/: uv run python -m unittest m4/supplied/test_review.py"""
import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABS = HERE.parents[1]
FIXTURE = LABS / "project" / "tests" / "fixtures" / "bundle-ok"

spec = importlib.util.spec_from_file_location("review", HERE / "review.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)

GOOD = {
    "schema": "annotation/1", "bundle_id": "inc-0900", "verdict": "diagnosed",
    "symptom": "The thing keeps stopping.",
    "decisive": [{"id": "E2", "line": "fatal: widget is not set"}],
    "probable_cause": "A setting is missing.", "missing": "",
}


class Review(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "m4").mkdir()
        (self.root / "pyproject.toml").write_text("")
        shutil.copytree(FIXTURE, self.root / "shared" / "bundles" / "seed" / "inc-0900")

    def run_review(self, annotation, raw=None):
        path = self.root / "ann.json"
        if raw is not None:
            path.write_text(raw)
        elif annotation is not None:
            path.write_text(json.dumps(annotation))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = review.main([str(path)], root=self.root)
        return code, out.getvalue(), err.getvalue()

    def good(self, **changes):
        return {**json.loads(json.dumps(GOOD)), **changes}

    def test_matching_annotation_exits_0_and_prints_explanation(self):
        code, out, _ = self.run_review(self.good())
        self.assertEqual(code, 0)
        self.assertIn("your verdict: diagnosed", out)
        self.assertIn("reference verdict: diagnosed", out)
        self.assertIn("you cited: E2", out)
        self.assertIn("the reference's decisive evidence: E2", out)
        self.assertIn("shared evidence: E2", out)
        self.assertIn("Your wording of the symptom and the cause is not checked: compare it with the explanation yourself.", out)
        self.assertIn("--- the expert's explanation ---\nDemo explanation.", out)
        self.assertIn("--- plausible wrong answers ---\nDemo wrong answers.", out)

    def test_whitespace_runs_are_ignored_in_quotation(self):
        ann = self.good(decisive=[{"id": "E2", "line": "  fatal:   widget is\tnot set "}])
        self.assertEqual(self.run_review(ann)[0], 0)

    def test_quotation_not_found_exits_1_and_shows_no_teaching(self):
        ann = self.good(decisive=[{"id": "E2", "line": "the widget was not set"}])
        code, out, _ = self.run_review(ann)
        self.assertEqual(code, 1)
        self.assertIn("E2 does not contain: the widget was not set", out)
        self.assertIn("  Copy the line from: uv run ft bundle show inc-0900 --item E2", out)
        self.assertIn("quotations: 1 of 1 not found in the evidence", out)
        for leak in ("Demo explanation", "Demo wrong", "reference verdict", "demo.mechanism"):
            self.assertNotIn(leak, out)

    def test_unknown_item_in_quotation_counts_as_not_found(self):
        code, out, _ = self.run_review(self.good(decisive=[{"id": "E8", "line": "fatal: widget is not set"}]))
        self.assertEqual(code, 1)
        self.assertIn("E8 does not contain", out)

    def test_diagnosed_needs_probable_cause(self):
        code, out, _ = self.run_review(self.good(probable_cause=""))
        self.assertEqual(code, 1)
        self.assertIn("probable_cause", out)
        self.assertNotIn("Demo explanation", out)

    def test_insufficient_evidence_needs_missing(self):
        code, out, _ = self.run_review(self.good(verdict="insufficient-evidence", probable_cause=""))
        self.assertEqual(code, 1)
        self.assertIn("missing", out)
        self.assertNotIn("Demo explanation", out)

    def test_different_verdict_exits_1_but_teaches(self):
        code, out, _ = self.run_review(self.good(verdict="healthy"))
        self.assertEqual(code, 1)
        self.assertIn("your verdict: healthy", out)
        self.assertIn("Demo explanation.", out)
        self.assertIn("verdict differs", out.strip().splitlines()[-1])
        self.assertIn("revise the annotation", out.strip().splitlines()[-1])

    def test_no_shared_evidence_exits_1(self):
        (self.root / "shared/bundles/seed/inc-0900/evidence/E3.txt").write_text("another line here\n")
        idx = self.root / "shared/bundles/seed/inc-0900/evidence/evidence.json"
        data = json.loads(idx.read_text())
        data["items"].append({"id": "E3", "kind": "x", "path": "E3.txt", "captured_s": 1, "lines": 1})
        idx.write_text(json.dumps(data))
        code, out, _ = self.run_review(self.good(decisive=[{"id": "E3", "line": "another line here"}]))
        self.assertEqual(code, 1)
        self.assertIn("shared evidence: none", out)
        self.assertIn("cited evidence", out.strip().splitlines()[-1])

    def test_schema_problems_exit_1(self):
        code, out, _ = self.run_review(self.good(verdict="maybe"))
        self.assertEqual(code, 1)
        self.assertIn("verdict", out)

    def test_empty_starter_fails_schema(self):
        starter = json.loads((HERE.parent / "starter" / "annotation.json").read_text())
        code, out, _ = self.run_review(starter)
        self.assertEqual(code, 1)

    def test_missing_file_exits_2(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = review.main([str(self.root / "nope.json")], root=self.root)
        self.assertEqual(code, 2)
        self.assertIn("nope.json", err.getvalue())

    def test_invalid_json_exits_2(self):
        self.assertEqual(self.run_review(None, raw="{nope")[0], 2)

    def test_unknown_bundle_exits_2(self):
        self.assertEqual(self.run_review(self.good(bundle_id="inc-0123"))[0], 2)

    def test_wrong_folder_exits_2(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = review.main(["x.json"], root=self.root / "elsewhere")
        self.assertEqual(code, 2)
        self.assertIn("labs", err.getvalue())

    def test_no_argument_exits_2(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(review.main([], root=self.root), 2)


if __name__ == "__main__":
    unittest.main()
