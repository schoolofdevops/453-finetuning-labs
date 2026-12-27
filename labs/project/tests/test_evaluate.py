"""Tests for ftkit.core.evaluate: scoring a prediction file against reference answers."""
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError, evaluate

LABS = Path(__file__).resolve().parents[2]
SEED = LABS / "shared" / "bundles" / "seed"
TASK = LABS / "project" / "tasks" / "k8s-rca"


def reference_answer(n):
    return json.loads((SEED / f"inc-{n:04d}" / "reference" / "answer.json").read_text(encoding="utf-8"))["answer"]


def line(n, answer, valid=True, run_id="20261227T000000-aaaa", system="demo", kind="diagnose"):
    return {"schema": "prediction/1", "run_id": run_id, "record_id": f"inc-{n:04d}.diagnose", "system": system, "kind": kind,
            "raw": json.dumps(answer), "output": answer if valid else None, "valid": valid, "invalid_reason": None,
            "latency_ms": None, "tokens_in": None, "tokens_out": None}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name) / "work"
        (self.work / "predictions").mkdir(parents=True)

    def predictions(self, lines, name="demo-train-20261227T000000-aaaa.jsonl", folder=None):
        path = (folder or self.work / "predictions") / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return path

    def run_eval(self, path, **kw):
        return evaluate.run(path, task_dir=TASK, seed_dir=SEED, **kw)

    def perfect(self):
        return [line(n, reference_answer(n)) for n in range(1, 13)]


class Scoring(Base):
    def test_the_reference_answers_score_perfectly(self):
        doc = self.run_eval(self.predictions(self.perfect()))
        m = doc["metrics"]
        self.assertEqual((doc["n"], doc["split"], doc["system"], doc["run_id"]), (12, "train", "demo", "20261227T000000-aaaa"))
        self.assertEqual((m["joint_accuracy"], m["evidence_precision"], m["evidence_recall"], m["abstention_rate"],
                          m["healthy_false_positive_rate"], m["valid_rate"]), (1.0, 1.0, 1.0, 1.0, 0.0, 1.0))
        self.assertEqual(doc["schema"], "scores/1")

    def test_files_are_written_beside_the_predictions(self):
        path = self.predictions(self.perfect())
        self.run_eval(path)
        stem = path.stem
        doc = json.loads((self.work / "scores" / f"{stem}.json").read_text())
        self.assertEqual(doc["per_record"], f"{stem}.records.jsonl")
        records = [json.loads(x) for x in (self.work / "scores" / f"{stem}.records.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 12)
        self.assertEqual((records[0]["schema"], records[0]["record_id"], records[0]["bundle_id"]), ("score-record/1", "inc-0001.diagnose", "inc-0001"))
        manifests = list((self.work / "runs").glob("*.json"))
        self.assertEqual(len(manifests), 1)
        manifest = json.loads(manifests[0].read_text())
        self.assertEqual((manifest["schema"], manifest["kind"], manifest["source"]["run_id"]), ("run/1", "eval", "20261227T000000-aaaa"))
        self.assertEqual(len(manifest["source"]["sha256"]), 64)

    def test_each_run_writes_a_new_manifest(self):
        path = self.predictions(self.perfect())
        self.run_eval(path)
        self.run_eval(path)
        self.assertEqual(len(list((self.work / "runs").glob("*.json"))), 2)

    def test_an_answer_marked_invalid_scores_as_invalid(self):
        lines = self.perfect()
        lines[0] = line(1, reference_answer(1), valid=False)
        doc = self.run_eval(self.predictions(lines))
        self.assertAlmostEqual(doc["metrics"]["valid_rate"], 11 / 12)
        self.assertEqual(doc["counts"]["joint_accuracy"], [9, 10])

    def test_an_answer_that_fails_the_contract_is_not_trusted(self):
        lines = self.perfect()
        bad = dict(reference_answer(1), evidence_ids=["E3", "E9"])
        lines[0] = line(1, bad)  # the file says valid, the contract says no
        doc = self.run_eval(self.predictions(lines))
        self.assertAlmostEqual(doc["metrics"]["valid_rate"], 11 / 12)

    def test_a_file_may_cover_some_incidents(self):
        doc = self.run_eval(self.predictions([line(1, reference_answer(1))]))
        self.assertEqual((doc["n"], doc["metrics"]["joint_accuracy"]), (1, 1.0))


class Refusals(Base):
    def test_unreadable_line_names_the_line(self):
        path = self.predictions(self.perfect())
        path.write_text(path.read_text() + "{oops\n")
        with self.assertRaisesRegex(KitError, "line 13"):
            self.run_eval(path)

    def test_missing_file(self):
        with self.assertRaisesRegex(KitError, "no such file"):
            self.run_eval(self.work / "predictions" / "nope.jsonl")

    def test_empty_file(self):
        with self.assertRaisesRegex(KitError, "no records"):
            self.run_eval(self.predictions([]))

    def test_duplicate_record(self):
        with self.assertRaisesRegex(KitError, "twice"):
            self.run_eval(self.predictions([line(1, reference_answer(1)), line(1, reference_answer(1))]))

    def test_unknown_incident(self):
        with self.assertRaisesRegex(KitError, "no bundle"):
            self.run_eval(self.predictions([line(99, reference_answer(1))]))

    def test_other_kinds_are_not_scored(self):
        with self.assertRaisesRegex(KitError, "diagnose"):
            self.run_eval(self.predictions([line(1, reference_answer(1), kind="rca")]))

    def test_split_must_match_the_incidents(self):
        path = self.predictions(self.perfect())
        self.assertEqual(self.run_eval(path, split="train")["split"], "train")
        with self.assertRaisesRegex(KitError, "train split, not test"):
            self.run_eval(path, split="test")

    def test_output_folder_is_needed_outside_a_work_folder(self):
        path = self.predictions(self.perfect(), folder=Path(self.tmp.name) / "elsewhere")
        with self.assertRaisesRegex(KitError, "--out"):
            self.run_eval(path)
        out = Path(self.tmp.name) / "scores-here"
        self.run_eval(path, out_dir=out)
        self.assertTrue(any(out.glob("*.json")))


class Impl(Base):
    def impl(self, body):
        path = Path(self.tmp.name) / "scorer_impl.py"
        path.write_text(body, encoding="utf-8")
        return path

    def test_your_score_record_replaces_the_kits(self):
        path = self.impl("import importlib.util as u\n"
                         f"s = u.spec_from_file_location('k', {str(TASK / 'scorer.py')!r}); k = u.module_from_spec(s); s.loader.exec_module(k)\n"
                         "def score_record(answer, reference):\n    row = k.score_record(answer, reference)\n"
                         "    row['joint_ok'] = False if row['joint_ok'] else row['joint_ok']\n    return row\n")
        doc = self.run_eval(self.predictions(self.perfect()), impl=path)
        self.assertEqual(doc["metrics"]["joint_accuracy"], 0.0)
        self.assertTrue(doc["scorer"].endswith("scorer_impl.py"))

    def test_a_missing_field_is_named(self):
        path = self.impl("def score_record(answer, reference):\n    return {'valid': True}\n")
        with self.assertRaisesRegex(KitError, "did not return.*joint_ok"):
            self.run_eval(self.predictions(self.perfect()), impl=path)

    def test_a_crash_is_reported_with_the_record(self):
        path = self.impl("def score_record(answer, reference):\n    return 1 / 0\n")
        with self.assertRaisesRegex(KitError, r"ZeroDivisionError on inc-0001.diagnose"):
            self.run_eval(self.predictions(self.perfect()), impl=path)

    def test_a_file_without_the_function(self):
        with self.assertRaisesRegex(KitError, "no function named score_record"):
            self.run_eval(self.predictions(self.perfect()), impl=self.impl("x = 1\n"))

    def test_a_file_that_does_not_load(self):
        with self.assertRaisesRegex(KitError, "could not be loaded"):
            self.run_eval(self.predictions(self.perfect()), impl=self.impl("def broken(:\n"))

    def test_a_missing_impl_file(self):
        with self.assertRaisesRegex(KitError, "not found"):
            self.run_eval(self.predictions(self.perfect()), impl=Path(self.tmp.name) / "none.py")


class Report(Base):
    def test_report_prints_percentages_and_counts(self):
        doc = self.run_eval(self.predictions(self.perfect()))
        text = evaluate.format_report(doc)
        self.assertIn("100.0%  (10 of 10)", text)
        self.assertIn("joint_accuracy", text)

    def test_a_metric_with_nothing_to_measure_says_so(self):
        doc = self.run_eval(self.predictions([line(1, reference_answer(1))]))
        self.assertRegex(evaluate.format_report(doc), r"abstention_rate\s+not measured")


if __name__ == "__main__":
    unittest.main()
