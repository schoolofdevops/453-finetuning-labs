"""Module 14: `ft report errors`, `ft report changes` and `ft report families --labels`."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ftkit import cli  # noqa: E402
from ftkit.core import analysis  # noqa: E402


def ft(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def rec(rid, expected, cause=None, *, verdict="same", valid=True, predicted="same", cause_ok=None, component_ok=None, correct=None):
    """One score-record/1 line. A fault is right when verdict, cause and component are right; others when the verdict matches."""
    if verdict == "same":
        verdict = expected
    if predicted == "same":
        predicted = cause if verdict == "diagnosed" else None
    if expected == "diagnosed":
        cause_ok = valid and verdict == "diagnosed" and predicted == cause if cause_ok is None else cause_ok
        component_ok = cause_ok if component_ok is None else component_ok
        correct = bool(cause_ok and component_ok) if correct is None else correct
    else:
        correct = (valid and verdict == expected) if correct is None else correct
    return {"schema": "score-record/1", "record_id": f"inc-{rid}.diagnose", "bundle_id": f"inc-{rid}", "valid": valid,
            "expected": expected, "verdict": verdict if valid else None, "cause_ok": cause_ok, "component_ok": component_ok,
            "joint_ok": cause_ok and component_ok if expected == "diagnosed" else None, "correct": correct,
            "expected_cause": cause if expected == "diagnosed" else None, "predicted_cause": predicted}


def write_scores(folder, name, records, system="F1", run_id="20261231T000000-aaaa", old=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if old:
        records = [{k: v for k, v in r.items() if k not in ("expected_cause", "predicted_cause")} for r in records]
    (folder / f"{name}.records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    doc = {"schema": "scores/1", "run_id": run_id, "system": system, "split": "val", "n": len(records), "metrics": {},
           "counts": {"joint_accuracy": [1, 2], "abstention_rate": [1, 1], "healthy_false_positive_rate": [0, 1], "valid_rate": [2, 2]},
           "by_family": {}, "scorer": "kit", "per_record": f"{name}.records.jsonl"}
    (folder / f"{name}.json").write_text(json.dumps(doc))
    return folder / f"{name}.json"


WC, TN, ENV = "config.wrong-command", "image.tag-not-found", "config.missing-env-var"


def mixed():
    """Records of every error type: config.wrong-command has 1 right and one of each fault error, image.tag-not-found 1 missed."""
    return [
        rec(1, "diagnosed", WC),
        rec(2, "diagnosed", WC, predicted=TN),                                    # wrong cause
        rec(3, "diagnosed", WC, cause_ok=True, component_ok=False),               # wrong component
        rec(4, "diagnosed", WC, valid=False, predicted="config.made-up"),         # invalid answer
        rec(5, "diagnosed", TN),
        rec(6, "diagnosed", TN, verdict="healthy"),                               # missed
        rec(7, "healthy"),
        rec(8, "healthy", verdict="diagnosed", predicted=ENV),                    # false alarm
        rec(9, "insufficient-evidence"),
        rec(10, "insufficient-evidence", verdict="healthy"),                      # wrong verdict
    ]


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class ErrorTypes(unittest.TestCase):
    def kind(self, **kw):
        base = {"expected": "diagnosed", "valid": True, "verdict": "diagnosed", "cause_ok": True, "component_ok": True, "correct": False}
        return analysis.error_type({**base, **kw})

    def test_a_right_record_has_no_error_type(self):
        self.assertIsNone(self.kind(correct=True))

    def test_an_answer_that_failed_the_contract_is_invalid_whatever_else_is_true(self):
        self.assertEqual(self.kind(valid=False, verdict=None, cause_ok=False), "invalid answer")
        self.assertEqual(self.kind(expected="healthy", valid=False, verdict=None), "invalid answer")

    def test_a_fault_answered_as_healthy_or_unclear_is_missed(self):
        self.assertEqual(self.kind(verdict="healthy", cause_ok=False, component_ok=False), "missed")
        self.assertEqual(self.kind(verdict="insufficient-evidence", cause_ok=False, component_ok=False), "missed")

    def test_a_wrong_cause_comes_before_a_wrong_component(self):
        self.assertEqual(self.kind(cause_ok=False, component_ok=False), "wrong cause")
        self.assertEqual(self.kind(cause_ok=False, component_ok=True), "wrong cause")

    def test_a_right_cause_with_a_wrong_component(self):
        self.assertEqual(self.kind(cause_ok=True, component_ok=False), "wrong component")

    def test_healthy_or_unclear_cases_answered_with_a_fault_are_false_alarms(self):
        self.assertEqual(self.kind(expected="healthy", cause_ok=None, component_ok=None), "false alarm")
        self.assertEqual(self.kind(expected="insufficient-evidence", cause_ok=None, component_ok=None), "false alarm")

    def test_healthy_and_unclear_mixed_up_is_a_wrong_verdict(self):
        self.assertEqual(self.kind(expected="healthy", verdict="insufficient-evidence", cause_ok=None, component_ok=None), "wrong verdict")
        self.assertEqual(self.kind(expected="insufficient-evidence", verdict="healthy", cause_ok=None, component_ok=None), "wrong verdict")


class Errors(Base):
    def report(self, records=None, **kw):
        path = write_scores(self.dir, "s", mixed() if records is None else records, **kw)
        return analysis.errors_report(path)

    def test_each_wrong_record_lands_in_exactly_one_error_type(self):
        doc = self.report()
        rows = {r["label"]: r for r in doc["rows"]}
        wc = rows[WC]
        self.assertEqual((wc["cases"], wc["right"]), (4, 1))
        self.assertEqual({k: wc["errors"][k] for k in analysis.ERROR_TYPES},
                         {"wrong cause": 1, "wrong component": 1, "invalid answer": 1, "missed": 0, "false alarm": 0, "wrong verdict": 0})
        for row in doc["rows"]:
            self.assertEqual(row["cases"], row["right"] + sum(row["errors"].values()))

    def test_rows_follow_the_taxonomy_then_healthy_then_insufficient_evidence(self):
        self.assertEqual([r["label"] for r in self.report()["rows"]], [WC, TN, "healthy", "insufficient-evidence"])

    def test_a_label_with_no_case_has_no_row(self):
        self.assertNotIn(ENV, [r["label"] for r in self.report()["rows"]])

    def test_the_largest_bucket_wins_and_names_the_row_it_is_in(self):
        records = mixed() + [rec(20, "diagnosed", WC, predicted=TN), rec(21, "diagnosed", WC, predicted=ENV)]
        doc = self.report(records)
        self.assertEqual(doc["largest"], {"label": WC, "error_type": "wrong cause", "count": 3, "tie": False, "tied_with": 0})
        self.assertEqual(doc["worst_row"]["label"], WC)
        self.assertEqual(doc["worst_row"]["record_ids"], ["inc-2.diagnose", "inc-3.diagnose", "inc-4.diagnose", "inc-20.diagnose", "inc-21.diagnose"])
        self.assertEqual(doc["worst_row"]["predicted"], [
            {"code": TN, "count": 2, "in_list": True}, {"code": "config.made-up", "count": 1, "in_list": False},
            {"code": ENV, "count": 1, "in_list": True}, {"code": WC, "count": 1, "in_list": True}])

    def test_a_tie_goes_to_the_first_label_in_taxonomy_order(self):
        doc = self.report()
        self.assertEqual(doc["largest"]["count"], 1)
        self.assertTrue(doc["largest"]["tie"])
        self.assertEqual((doc["largest"]["label"], doc["largest"]["error_type"]), (WC, "wrong cause"))

    def test_an_answer_with_no_cause_code_is_counted_as_none(self):
        records = [rec(1, "diagnosed", WC, verdict="healthy"), rec(2, "diagnosed", WC, predicted=TN, verdict="diagnosed")]
        doc = self.report(records)
        self.assertEqual({p["code"]: p["count"] for p in doc["worst_row"]["predicted"]}, {None: 1, TN: 1})

    def test_nothing_wrong(self):
        doc = self.report([rec(1, "diagnosed", WC), rec(2, "healthy")])
        self.assertIsNone(doc["largest"])
        self.assertEqual(doc["wrong"], 0)

    def test_old_record_files_are_refused_with_the_way_out(self):
        path = write_scores(self.dir, "old", mixed(), old=True)
        code, out, err = ft("report", "errors", str(path))
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error: "))
        self.assertIn("ft eval", err)
        self.assertEqual(len(err.strip().splitlines()), 1)


class ErrorsCommand(Base):
    def test_the_table_and_the_three_closing_lines(self):
        path = write_scores(self.dir, "s", mixed() + [rec(20, "diagnosed", WC, predicted=TN)])
        code, out, err = ft("report", "errors", str(path))
        self.assertEqual((code, err), (0, ""))
        header = out.splitlines()[1]
        for word in ("cases", "right", "wrong cause", "wrong component", "invalid answer", "missed", "false alarm"):
            self.assertIn(word, header)
        self.assertTrue(any(l.startswith(WC) and l.split()[1:3] == ["5", "1"] for l in out.splitlines()), out)
        self.assertIn(f"largest bucket: {WC}, wrong cause, 2", out)
        self.assertIn("inc-2.diagnose", out)
        self.assertIn("config.made-up (not in the list)", out)
        self.assertNotIn("rung", out)

    def test_a_tie_is_named(self):
        path = write_scores(self.dir, "s", mixed())
        _, out, _ = ft("report", "errors", str(path))
        self.assertIn("tie", out)

    def test_json_is_one_object(self):
        path = write_scores(self.dir, "s", mixed())
        code, out, _ = ft("report", "errors", str(path), "--json")
        doc = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(doc["wrong"], 6)
        self.assertEqual(doc["records"], 10)
        self.assertIn("rows", doc)
        self.assertIn("worst_row", doc)

    def test_nothing_wrong_says_so_and_exits_0(self):
        path = write_scores(self.dir, "s", [rec(1, "diagnosed", WC), rec(2, "healthy")])
        code, out, _ = ft("report", "errors", str(path))
        self.assertEqual(code, 0)
        self.assertIn("no wrong answers", out)
        self.assertNotIn("largest bucket", out)

    def test_a_missing_score_file_is_2(self):
        code, _, err = ft("report", "errors", str(self.dir / "nope.json"))
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error: "))

    def test_a_missing_record_file_is_2(self):
        path = write_scores(self.dir, "s", mixed())
        (self.dir / "s.records.jsonl").unlink()
        code, _, err = ft("report", "errors", str(path))
        self.assertEqual(code, 2)
        self.assertIn("s.records.jsonl", err)

    def test_a_file_that_is_not_a_score_file_is_2(self):
        other = self.dir / "x.json"
        other.write_text(json.dumps({"schema": "pick/1"}))
        self.assertEqual(ft("report", "errors", str(other))[0], 2)


class Changes(Base):
    def files(self):
        before = [rec(1, "diagnosed", WC, predicted=TN),   # fixed
                  rec(2, "diagnosed", WC),                  # broken
                  rec(3, "diagnosed", TN, verdict="healthy"),  # still wrong
                  rec(4, "healthy"),                        # still right
                  rec(5, "healthy"),
                  rec(6, "insufficient-evidence", verdict="healthy")]
        after = [rec(1, "diagnosed", WC),
                 rec(2, "diagnosed", WC, predicted=TN),
                 rec(3, "diagnosed", TN, verdict="healthy"),
                 rec(4, "healthy"),
                 rec(5, "healthy"),
                 rec(6, "insufficient-evidence")]
        return (write_scores(self.dir, "before", before, system="F1", run_id="r1"),
                write_scores(self.dir, "after", list(reversed(after)), system="F1", run_id="r2"))

    def test_the_four_groups(self):
        a, b = self.files()
        doc = analysis.changes_report(a, b)
        self.assertEqual(doc["fixed"], ["inc-1.diagnose", "inc-6.diagnose"])
        self.assertEqual(doc["broken"], ["inc-2.diagnose"])
        self.assertEqual(doc["still_wrong"], ["inc-3.diagnose"])
        self.assertEqual(doc["still_right"], 2)

    def test_changed_labels_show_before_and_after(self):
        a, b = self.files()
        rows = {r["label"]: r for r in analysis.changes_report(a, b)["labels"]}
        self.assertEqual(rows[WC], {"label": WC, "cases": 2, "before": 1, "after": 1, "fixed": 1, "broken": 1})
        self.assertEqual((rows["insufficient-evidence"]["before"], rows["insufficient-evidence"]["after"]), (0, 1))
        self.assertNotIn(TN, rows)
        self.assertNotIn("healthy", rows)

    def test_command_output(self):
        a, b = self.files()
        code, out, err = ft("report", "changes", str(a), str(b))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("fixed (wrong before, right after): 2", out)
        self.assertIn("broken (right before, wrong after): 1", out)
        self.assertIn("still wrong: 1", out)
        self.assertIn("still right: 2", out)
        self.assertIn("inc-2.diagnose", out)
        self.assertIn(f"{WC}", out)
        self.assertIn("1 of 2 -> 1 of 2", out)
        self.assertIn("0 of 1 -> 1 of 1", out)

    def test_json(self):
        a, b = self.files()
        code, out, _ = ft("report", "changes", str(a), str(b), "--json")
        doc = json.loads(out)
        self.assertEqual((code, doc["still_right"], doc["broken"]), (0, 2, ["inc-2.diagnose"]))

    def test_different_incidents_are_refused(self):
        a = write_scores(self.dir, "a", [rec(1, "healthy"), rec(2, "healthy")])
        b = write_scores(self.dir, "b", [rec(1, "healthy"), rec(3, "healthy")])
        code, out, err = ft("report", "changes", str(a), str(b))
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error: "))
        self.assertIn("inc-2.diagnose", err)
        self.assertIn("inc-3.diagnose", err)

    def test_old_files_are_refused_with_the_way_out(self):
        a = write_scores(self.dir, "a", [rec(1, "healthy")], old=True)
        b = write_scores(self.dir, "b", [rec(1, "healthy")])
        code, _, err = ft("report", "changes", str(a), str(b))
        self.assertEqual(code, 2)
        self.assertIn("ft eval", err)

    def test_nothing_changed_is_exit_0(self):
        a = write_scores(self.dir, "a", [rec(1, "healthy")])
        code, out, _ = ft("report", "changes", str(a), str(a))
        self.assertEqual(code, 0)
        self.assertIn("no label changed", out)


class FamiliesLabels(Base):
    def docs(self):
        paths = []
        for i, system in enumerate(("F1", "F1")):
            paths.append(str(write_scores(self.dir, f"s{i}", [rec(1, "healthy")], system=system)))
        return paths

    def test_default_output_has_the_system_names(self):
        code, out, _ = ft("report", "families", *self.docs())
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[0].split()[2:], ["F1", "F1"])

    def test_labels_replace_the_system_names(self):
        code, out, _ = ft("report", "families", *self.docs(), "--labels", "step 300,a-long-heading-here")
        self.assertEqual(code, 0)
        head = out.splitlines()[0]
        self.assertIn("step 300", head)
        self.assertIn("a-long-heading-here", head)
        self.assertNotIn("F1", head)
        second = head.index("a-long-heading-here")
        row = next(l for l in out.splitlines() if l.startswith("all faults"))
        self.assertEqual(row[second:second + 6], "1 of 2")  # the cells line up under the longer heading

    def test_the_wrong_number_of_labels_is_2(self):
        code, out, err = ft("report", "families", *self.docs(), "--labels", "a,b,c")
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error: "))
        self.assertIn("3", err)
        self.assertIn("2", err)

    def test_an_empty_label_is_2(self):
        code, _, err = ft("report", "families", *self.docs(), "--labels", "a,")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
