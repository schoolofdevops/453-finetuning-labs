"""Tests for `ft bundle show` and `ft bundle validate`. Run from labs/: uv run python -m unittest discover -s project/tests"""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ftkit import cli
from ftkit.core import KitError
from ftkit.core import bundlecheck

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "bundle-ok"


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bundle = self.root / "inc-0900"
        shutil.copytree(FIXTURE, self.bundle)

    def edit_json(self, rel, fn):
        path = self.bundle / rel
        data = json.loads(path.read_text())
        fn(data)
        path.write_text(json.dumps(data))


class Summary(Base):
    def test_one_line_per_item_with_computed_line_counts(self):
        self.edit_json("evidence/evidence.json", lambda d: d["items"][0].update(lines=999))
        text = bundlecheck.summary(self.bundle)
        self.assertIn("bundle inc-0900 (recorded on kind, captured at +120s)", text)
        self.assertIn("E1  events", text)
        self.assertRegex(text, r"E1  events\s+4 lines")
        self.assertRegex(text, r"E2  logs\s+2 lines")
        self.assertNotIn("999", text)

    def test_ends_with_the_hint_to_show_one_item(self):
        self.assertTrue(bundlecheck.summary(self.bundle).splitlines()[-1].startswith("show one item: uv run ft bundle show inc-0900 --item E"))

    def test_gives_nothing_away(self):
        text = bundlecheck.summary(self.bundle)
        for word in ("demo.mechanism", "demo-family", "fault", "draft", "case_type"):
            self.assertNotIn(word, text)


class ShowItem(Base):
    def test_numbers_lines_and_keeps_text(self):
        text = bundlecheck.show_item(self.bundle, "E2")
        self.assertEqual(text, "[E2] logs (captured at +120s)\n1  starting\n2  fatal: widget is not set")

    def test_number_width_follows_the_largest_number(self):
        (self.bundle / "evidence" / "E1-events.txt").write_text("\n".join(f"l{i}" for i in range(1, 11)) + "\n")
        lines = bundlecheck.show_item(self.bundle, "E1").splitlines()
        self.assertEqual(lines[1], " 1  l1")
        self.assertEqual(lines[10], "10  l10")

    def test_empty_item(self):
        (self.bundle / "evidence" / "E2-logs.txt").write_text("")
        self.assertEqual(bundlecheck.show_item(self.bundle, "E2"), "[E2] logs (captured at +120s)\n(this item is empty)")

    def test_unknown_item_lists_known_ids(self):
        with self.assertRaises(KitError) as ctx:
            bundlecheck.show_item(self.bundle, "E9")
        self.assertIn("E1, E2", str(ctx.exception))

    def test_never_reads_reference_or_teaching(self):
        (self.bundle / "reference" / "answer.json").write_text("SENTINEL")
        (self.bundle / "teaching" / "explanation.md").write_text("SENTINEL")
        self.assertNotIn("SENTINEL", bundlecheck.summary(self.bundle) + bundlecheck.show_item(self.bundle, "E1"))


class Validate(Base):
    def test_fixture_is_valid(self):
        self.assertEqual(bundlecheck.validate_bundle(self.bundle), [])

    def test_bad_case_type(self):
        self.edit_json("bundle.json", lambda d: d.update(case_type="broken"))
        self.assertTrue(any("case_type" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_family_must_be_null_unless_fault(self):
        self.edit_json("bundle.json", lambda d: d.update(case_type="healthy"))
        self.assertTrue(any("family" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_bad_review_status(self):
        self.edit_json("bundle.json", lambda d: d["review"].update(status="maybe"))
        self.assertTrue(any("status" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_listed_file_must_exist(self):
        (self.bundle / "evidence" / "E2-logs.txt").unlink()
        self.assertTrue(any("E2-logs.txt" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_path_cannot_leave_evidence(self):
        self.edit_json("evidence/evidence.json", lambda d: d["items"][0].update(path="../bundle.json"))
        self.assertTrue(any("outside" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_duplicate_ids(self):
        self.edit_json("evidence/evidence.json", lambda d: d["items"][1].update(id="E1"))
        self.assertTrue(any("more than once" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_missing_bundle_json(self):
        (self.bundle / "bundle.json").unlink()
        self.assertTrue(any("bundle.json" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_verdict_must_agree_with_case_type(self):
        self.edit_json("reference/answer.json", lambda d: d["answer"].update(verdict="healthy", cause_code=None, component=None))
        self.assertTrue(any("verdict" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_cause_code_must_equal_mechanism(self):
        self.edit_json("reference/answer.json", lambda d: d["answer"].update(cause_code="other"))
        self.assertTrue(any("cause_code" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_diagnosed_needs_component_object(self):
        self.edit_json("reference/answer.json", lambda d: d["answer"].update(component=None))
        self.assertTrue(any("component" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_not_diagnosed_needs_null_cause_and_component(self):
        self.edit_json("bundle.json", lambda d: d.update(case_type="healthy", family=None, mechanism=None))
        self.edit_json("reference/answer.json", lambda d: d["answer"].update(verdict="healthy"))
        self.assertTrue(any("must be null" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_insufficient_evidence_needs_an_unknown(self):
        self.edit_json("bundle.json", lambda d: d.update(case_type="insufficient-evidence", family=None, mechanism=None))
        self.edit_json("reference/answer.json", lambda d: d["answer"].update(verdict="insufficient-evidence", cause_code=None, component=None))
        self.assertTrue(any("unknown" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_cited_id_must_exist(self):
        self.edit_json("reference/answer.json", lambda d: d.update(supporting_ids=["E7"]))
        self.assertTrue(any("E7" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_claim_text_must_be_in_cited_item(self):
        self.edit_json("reference/answer.json", lambda d: d["claims"][0]["evidence"][0].update(contains="not in there"))
        self.assertTrue(any("E2 does not contain" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_teaching_files_needed(self):
        (self.bundle / "teaching" / "wrong-answers.md").unlink()
        self.assertTrue(any("wrong-answers.md" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_minimum_evidence_ids_must_exist(self):
        self.edit_json("teaching/minimum-evidence.json", lambda d: d.update(evidence_ids=["E5"]))
        self.assertTrue(any("E5" in p for p in bundlecheck.validate_bundle(self.bundle)))

    def test_reference_is_optional(self):
        shutil.rmtree(self.bundle / "reference")
        self.assertEqual(bundlecheck.validate_bundle(self.bundle), [])

    def test_unreadable_json_is_a_problem_not_a_crash(self):
        (self.bundle / "evidence" / "evidence.json").write_text("{nope")
        self.assertTrue(bundlecheck.validate_bundle(self.bundle))


class BundleDirs(Base):
    def test_single_bundle_folder(self):
        self.assertEqual(bundlecheck.bundle_dirs(self.bundle), [self.bundle])

    def test_folder_of_bundles_skips_partial_and_sorts(self):
        shutil.copytree(FIXTURE, self.root / "inc-0800")
        shutil.copytree(FIXTURE, self.root / "inc-0950.partial")
        self.assertEqual([p.name for p in bundlecheck.bundle_dirs(self.root)], ["inc-0800", "inc-0900"])

    def test_missing_path_and_empty_folder(self):
        with self.assertRaises(KitError):
            bundlecheck.bundle_dirs(self.root / "nope")
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(KitError):
            bundlecheck.bundle_dirs(empty)


class Cli(Base):
    def test_show_summary(self):
        code, out, _ = run_cli("bundle", "show", str(self.bundle))
        self.assertEqual(code, 0)
        self.assertIn("E2  logs", out)

    def test_show_item(self):
        code, out, _ = run_cli("bundle", "show", str(self.bundle), "--item", "E2")
        self.assertEqual(code, 0)
        self.assertIn("2  fatal: widget is not set", out)

    def test_show_unknown_item_exits_2(self):
        code, _, err = run_cli("bundle", "show", str(self.bundle), "--item", "E9")
        self.assertEqual(code, 2)
        self.assertIn("E1, E2", err)

    def test_show_unknown_bundle_exits_2(self):
        code, _, err = run_cli("bundle", "show", "inc-nope")
        self.assertEqual(code, 2)

    def test_validate_ok(self):
        code, out, _ = run_cli("bundle", "validate", str(self.bundle))
        self.assertEqual(code, 0)
        self.assertIn("ok       inc-0900  2 items  review: draft", out)
        self.assertEqual(out.splitlines()[-1], "1 bundles checked: 0 invalid")
        self.assertNotIn("demo.mechanism", out)
        self.assertNotIn("fault", out)

    def test_validate_invalid_exits_1_with_indented_problems(self):
        self.edit_json("bundle.json", lambda d: d.update(case_type="broken"))
        code, out, _ = run_cli("bundle", "validate", str(self.bundle))
        self.assertEqual(code, 1)
        self.assertIn("invalid  inc-0900", out)
        self.assertTrue(any(line.startswith("  ") for line in out.splitlines()))
        self.assertEqual(out.splitlines()[-1], "1 bundles checked: 1 invalid")

    def test_validate_missing_path_exits_2(self):
        code, _, err = run_cli("bundle", "validate", str(self.root / "nope"))
        self.assertEqual(code, 2)

    def test_validate_folder_of_bundles(self):
        shutil.copytree(FIXTURE, self.root / "inc-0800")
        code, out, _ = run_cli("bundle", "validate", str(self.root))
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[-1], "2 bundles checked: 0 invalid")

    def test_bundle_without_action_exits_2(self):
        code, _, _ = run_cli("bundle")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
