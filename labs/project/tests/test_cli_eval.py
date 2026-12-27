"""Tests for `ft eval`, `ft test` and `ft criteria`: exit codes and output, in process."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ftkit import cli
from ftkit.core.schema import load_schema, validate

LABS = Path(__file__).resolve().parents[2]
SEED = LABS / "shared" / "bundles" / "seed"
TASK = LABS / "project" / "tasks" / "k8s-rca"


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def prediction(n, run_id="20261227T000000-aaaa"):
    answer = json.loads((SEED / f"inc-{n:04d}" / "reference" / "answer.json").read_text())["answer"]
    return {"schema": "prediction/1", "run_id": run_id, "record_id": f"inc-{n:04d}.diagnose", "system": "demo", "kind": "diagnose",
            "raw": json.dumps(answer), "output": answer, "valid": True, "invalid_reason": None,
            "latency_ms": None, "tokens_in": None, "tokens_out": None}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)


class Eval(Tmp):
    def setUp(self):
        super().setUp()
        folder = self.dir / "work" / "predictions"
        folder.mkdir(parents=True)
        self.pred = folder / "demo-train-20261227T000000-aaaa.jsonl"
        self.pred.write_text("".join(json.dumps(prediction(n)) + "\n" for n in (1, 2, 3, 4)))

    def test_scores_a_file_and_says_where_it_wrote(self):
        code, out, err = run("eval", "--pred", str(self.pred))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("joint_accuracy", out)
        self.assertIn("100.0%", out)
        self.assertIn(str(self.dir / "work" / "scores" / "demo-train-20261227T000000-aaaa.json"), out)
        self.assertTrue((self.dir / "work" / "scores" / "demo-train-20261227T000000-aaaa.json").is_file())

    def test_json_prints_one_object_and_nothing_else(self):
        code, out, _ = run("eval", "--pred", str(self.pred), "--json")
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual((doc["schema"], doc["n"]), ("scores/1", 4))
        self.assertNotIn("_written", doc)

    def test_the_scores_file_fits_its_schema(self):
        run("eval", "--pred", str(self.pred))
        doc = json.loads(next((self.dir / "work" / "scores").glob("*.json")).read_text())
        self.assertEqual(validate(doc, load_schema("scores/1")), [])
        for text in self.pred.read_text().splitlines():
            self.assertEqual(validate(json.loads(text), load_schema("prediction/1")), [])

    def test_the_test_split_cannot_be_scored_yet(self):
        code, _, err = run("eval", "--pred", str(self.pred), "--split", "test")
        self.assertEqual(code, 2)
        self.assertIn("train split, not test", err)

    def test_a_missing_file_exits_2(self):
        code, _, err = run("eval", "--pred", str(self.dir / "nope.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("no such file", err)

    def test_a_low_score_is_still_exit_0(self):
        bad = prediction(1)
        bad["output"]["cause_code"] = "image.tag-not-found"
        self.pred.write_text(json.dumps(bad) + "\n")
        code, out, _ = run("eval", "--pred", str(self.pred))
        self.assertEqual(code, 0)
        self.assertIn("0.0%", out)

    def test_an_impl_file_without_the_function_exits_2(self):
        impl = self.dir / "mine.py"
        impl.write_text("import json\nfrom pathlib import Path\n")
        code, _, err = run("eval", "--pred", str(self.pred), "--impl", str(impl))
        self.assertEqual(code, 2)
        self.assertIn("no function named score_record", err)


class Seal(Tmp):
    def setUp(self):
        super().setUp()
        self.payload = b"placeholder bytes"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.checksum = self.dir / "test-demo.sha256"
        self.checksum.write_text(f"{self.digest}  test-demo.tar.gz\n")
        self.archive = self.dir / "test-demo.tar.gz"
        self.archive.write_bytes(self.payload)

    def test_seal_check_records_and_prints(self):
        record = self.dir / "work" / "sealed.json"
        code, out, _ = run("test", "seal-check", "--checksum", str(self.checksum), "--record", str(record))
        self.assertEqual(code, 0)
        self.assertIn("dataset: demo", out)
        self.assertIn(f"sha256: {self.digest}", out)
        self.assertIn("not opened", out)
        saved = json.loads(record.read_text())
        self.assertEqual(validate(saved, load_schema("sealed/1")), [])

    def test_seal_check_verifies_an_archive(self):
        code, out, _ = run("test", "seal-check", "--checksum", str(self.checksum), "--archive", str(self.archive))
        self.assertEqual(code, 0)
        self.assertIn("match the checksum", out)
        self.archive.write_bytes(b"changed")
        code, _, err = run("test", "seal-check", "--checksum", str(self.checksum), "--archive", str(self.archive))
        self.assertEqual(code, 2)
        self.assertIn("does not match", err)

    def test_without_a_checksum_file_the_school_has_not_published_one(self):
        code, _, err = run("test", "seal-check")
        self.assertEqual(code, 2)
        self.assertIn("--checksum", err)

    def test_open_is_refused(self):
        code, _, err = run("test", "open")
        self.assertEqual(code, 2)
        self.assertIn("sealed until module 15", err)

    def test_test_needs_an_action(self):
        self.assertEqual(run("test")[0], 2)


class Criteria(Tmp):
    def mine(self, **change):
        doc = json.loads((TASK / "criteria.json").read_text())
        for entry in doc["criteria"]:
            entry.update(change.get(entry["id"], {}))
        path = self.dir / "criteria.json"
        path.write_text(json.dumps(doc))
        return path

    def test_a_valid_file_is_listed(self):
        code, out, _ = run("criteria", "check", str(self.mine()))
        self.assertEqual(code, 0)
        self.assertIn("joint_accuracy >= 0.75 on F1", out)
        self.assertIn("sha256:", out)

    def test_an_empty_threshold_exits_1(self):
        code, out, _ = run("criteria", "check", str(self.mine(joint={"value": None})))
        self.assertEqual(code, 1)
        self.assertIn("invalid: joint: value: must be a number", out)
        self.assertIn("1 problem", out)

    def test_freeze_then_edit(self):
        path, lock = self.mine(), self.dir / "work" / "lock.json"
        code, out, _ = run("criteria", "check", str(path), "--lock", str(lock))
        self.assertEqual(code, 0)
        self.assertIn("frozen", out)
        code, out, _ = run("criteria", "check", str(path), "--lock", str(lock))
        self.assertEqual((code, "unchanged" in out), (0, True))
        self.mine(joint={"value": 0.5})
        code, out, _ = run("criteria", "check", str(path), "--lock", str(lock))
        self.assertEqual(code, 1)
        self.assertIn("edited after it was frozen", out)

    def test_a_missing_file_exits_2(self):
        self.assertEqual(run("criteria", "check", str(self.dir / "none.json"))[0], 2)

    def test_criteria_needs_an_action(self):
        self.assertEqual(run("criteria")[0], 2)


class Schemas(unittest.TestCase):
    def test_a_scores_file_with_a_wrong_metric_type_is_flagged(self):
        doc = {"schema": "scores/1", "run_id": "r", "system": "s", "split": "train", "n": 1, "metrics": {"joint_accuracy": "high"},
               "counts": {}, "by_family": {}, "scorer": "kit", "per_record": "x.jsonl"}
        self.assertTrue(validate(doc, load_schema("scores/1")))

    def test_a_sealed_record_must_say_it_was_not_opened(self):
        doc = {"schema": "sealed/1", "dataset": "demo", "sha256": "0" * 64, "archive": "a", "opened": True, "verified": None}
        self.assertTrue(validate(doc, load_schema("sealed/1")))


if __name__ == "__main__":
    unittest.main()
