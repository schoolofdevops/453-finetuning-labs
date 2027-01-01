"""Module 14: `ft check` reads change-log/1, release-candidate/1 and adapter-prompts/1 files."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train_read import counts, write_score  # noqa: E402

from ftkit.core.check import check_dir  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402

SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64


def train_manifest(run_id, checkpoints, last_sha, kind="train"):
    return {"schema": "run/1", "run_id": run_id, "kind": kind, "evidence": "measured", "system": None,
            "model": {"key": "base", "adapter_sha256": last_sha},
            "dataset": {"dataset": "train", "records": 10, "sha256": "x"},
            "train": {"checkpoints": checkpoints}}


def change_log(**changes):
    doc = {"schema": "change-log/1", "from_run": "run-one", "to_run": "run-two",
           "bucket": {"label": "config.wrong-command", "error_type": "wrong cause", "count": 4},
           "changes": [{"what": "added 6 records for config.wrong-command", "why": "the model had seen none"}],
           "result": "Four of the five records in the bucket are right now."}
    doc.update(changes)
    return doc


def candidate(**changes):
    doc = {"schema": "release-candidate/1", "run_id": "run-two", "step": 600, "adapter_sha256": SHA_B, "compared_with": "run-one",
           "metrics": ["joint_accuracy", "healthy_false_positive_rate"], "reason": "It names the right cause on more validation incidents."}
    doc.update(changes)
    return doc


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "work"
        (self.work / "runs").mkdir(parents=True)
        self.put_run("run-one", [{"step": 300, "adapter_sha256": SHA_A}, {"step": 600, "adapter_sha256": SHA_C}], SHA_C)
        self.put_run("run-two", [{"step": 300, "adapter_sha256": SHA_A}, {"step": 600, "adapter_sha256": SHA_B}], SHA_B)

    def put_run(self, run_id, checkpoints, last, kind="train"):
        (self.work / "runs" / f"{run_id}.json").write_text(json.dumps(train_manifest(run_id, checkpoints, last, kind)))

    def put(self, name, doc):
        (self.work / name).write_text(json.dumps(doc))

    def problems(self, name="x.json"):
        count, found = check_dir(self.work)
        # The score files the helper writes are not complete scores/1 files; only the file under test matters here.
        return [f for f in found if "/scores/" not in f]


class ChangeLog(Folder):
    def test_a_filled_log_with_two_training_runs_is_valid(self):
        self.put("changes.json", change_log())
        self.assertEqual(self.problems(), [])

    def test_a_starter_with_nulls_says_it_is_not_filled_in_yet(self):
        self.put("changes.json", change_log(from_run=None, to_run="", bucket={"label": None, "error_type": "", "count": None},
                                            changes=[], result=None))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("not filled in yet", found[0])
        for name in ("from_run", "to_run", "bucket.label", "bucket.error_type", "bucket.count", "changes", "result"):
            self.assertIn(name, found[0])

    def test_a_change_without_a_reason_is_not_filled_in_yet(self):
        self.put("changes.json", change_log(changes=[{"what": "more records", "why": ""}]))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("not filled in yet", found[0])
        self.assertIn("changes[0].why", found[0])

    def test_a_run_with_no_manifest_is_a_problem_that_names_the_run_id(self):
        self.put("changes.json", change_log(from_run="run-missing"))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("run-missing", found[0])
        self.assertIn("from_run", found[0])

    def test_a_run_that_is_not_a_training_run_is_a_problem(self):
        self.put_run("run-pred", [], None, kind="predict")
        self.put("changes.json", change_log(to_run="run-pred"))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("run-pred", found[0])
        self.assertIn("predict", found[0])

    def test_with_no_runs_folder_both_runs_are_reported(self):
        for p in (self.work / "runs").glob("*.json"):
            p.unlink()
        self.put("changes.json", change_log())
        found = self.problems()
        self.assertEqual(len(found), 2)
        self.assertTrue(any("run-one" in f for f in found) and any("run-two" in f for f in found))

    def test_the_same_run_twice_is_a_problem(self):
        self.put("changes.json", change_log(to_run="run-one"))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("same run", found[0])

    def test_an_error_type_that_is_not_one_of_the_six_is_a_problem(self):
        self.put("changes.json", change_log(bucket={"label": "healthy", "error_type": "bad luck", "count": 2}))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("error_type", found[0])

    def test_a_count_of_zero_is_a_problem(self):
        self.put("changes.json", change_log(bucket={"label": "healthy", "error_type": "false alarm", "count": 0}))
        self.assertEqual(len(self.problems()), 1)

    def test_a_run_id_that_is_a_path_is_refused_without_reading_it(self):
        self.put("changes.json", change_log(from_run="../runs/run-one"))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("from_run", found[0])

    def test_a_log_inside_a_jsonl_line_is_only_checked_for_its_schema(self):
        (self.work / "x.jsonl").write_text(json.dumps(change_log(from_run="nowhere")) + "\n")
        self.assertEqual(self.problems(), [])


class ReleaseCandidate(Folder):
    def scored(self, run_id="run-two", sha=SHA_B, step_counts=((55, 60),)):
        write_score(self.work, f"score-{run_id}", sha, counts(step_counts[0]))

    def test_a_scored_checkpoint_of_a_training_run_is_valid(self):
        self.scored()
        self.put("candidate.json", candidate())
        self.assertEqual(self.problems(), [])

    def test_a_starter_with_nulls_says_it_is_not_filled_in_yet(self):
        self.put("candidate.json", candidate(run_id=None, step=None, adapter_sha256="", compared_with=None, metrics=[], reason=""))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("not filled in yet", found[0])
        for name in ("run_id", "step", "adapter_sha256", "compared_with", "metrics", "reason"):
            self.assertIn(name, found[0])

    def test_a_run_with_no_manifest(self):
        self.scored()
        self.put("candidate.json", candidate(run_id="run-gone"))
        found = self.problems()
        self.assertTrue(any("run-gone" in f for f in found), found)

    def test_a_step_that_is_not_a_checkpoint_lists_the_ones_that_are(self):
        self.scored()
        self.put("candidate.json", candidate(step=450))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("450", found[0])
        self.assertIn("300, 600", found[0])

    def test_a_checksum_that_is_not_the_checkpoints(self):
        self.scored()
        self.put("candidate.json", candidate(adapter_sha256=SHA_A))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("checksum", found[0])

    def test_a_checkpoint_that_was_never_scored(self):
        self.put("candidate.json", candidate())
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("not scored", found[0])
        self.assertIn("ft eval", found[0])

    def test_a_score_of_another_checkpoint_does_not_count(self):
        write_score(self.work, "other", SHA_A, counts((50, 60)))
        self.put("candidate.json", candidate())
        self.assertEqual(len(self.problems()), 1)

    def test_the_last_checkpoint_without_its_own_checksum_uses_the_runs_checksum(self):
        self.put_run("run-two", [{"step": 300, "adapter_sha256": SHA_A}, {"step": 600}], SHA_B)
        self.scored()
        self.put("candidate.json", candidate())
        self.assertEqual(self.problems(), [])

    def test_compared_with_must_be_another_training_run(self):
        self.scored()
        self.put("candidate.json", candidate(compared_with="run-two"))
        self.assertTrue(any("compared_with" in f for f in self.problems()))
        self.put("candidate.json", candidate(compared_with="run-absent"))
        found = self.problems()
        self.assertTrue(any("run-absent" in f for f in found))
        self.put_run("run-pred", [], None, kind="predict")
        self.put("candidate.json", candidate(compared_with="run-pred"))
        self.assertTrue(any("run-pred" in f and "predict" in f for f in self.problems()))

    def test_a_metric_that_is_not_a_score_name(self):
        self.scored()
        self.put("candidate.json", candidate(metrics=["vibes"]))
        self.assertTrue(self.problems())

    def test_a_checksum_that_is_not_64_hex_digits(self):
        self.put("candidate.json", candidate(adapter_sha256="abc"))
        self.assertTrue(self.problems())


class AdapterPromptsSchema(unittest.TestCase):
    def doc(self):
        return {"schema": "adapter-prompts/1", "run_id": "r", "adapter_sha256": SHA_A,
                "items": [{"id": "p1", "prompt": "hi", "base": "hello", "adapter": "hello", "same": True}]}

    def test_a_good_file(self):
        self.assertEqual(validate(self.doc(), load_schema("adapter-prompts/1")), [])

    def test_an_item_without_the_comparison(self):
        doc = self.doc()
        del doc["items"][0]["same"]
        self.assertTrue(validate(doc, load_schema("adapter-prompts/1")))

    def test_no_items(self):
        doc = self.doc()
        doc["items"] = []
        self.assertTrue(validate(doc, load_schema("adapter-prompts/1")))


if __name__ == "__main__":
    unittest.main()
