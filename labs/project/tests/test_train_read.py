"""Tests for reading a training run back (module 13): `ft train curve`, `ft train checkpoints`, the checkpoint pick, system F1, the pins.

They run on the laptop: the fake backend of test_train.py trains, the prediction and score files are written by hand.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train import FakeTrainBackend  # noqa: E402
from test_train_m13 import InTmp  # noqa: E402

from ftkit import cli  # noqa: E402
from ftkit.core import KitError, train, trainread  # noqa: E402
from ftkit.core.check import check_dir  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402

LABS = Path(__file__).resolve().parents[2]
TASK = json.loads((LABS / "project" / "tasks" / "k8s-rca" / "task.json").read_text())


def ft(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def write_score(work, run_id, adapter_sha, counts, split="val", system="F1", predict_manifest=True):
    """A prediction run manifest and the score file `ft eval` writes for it, as the laptop holds them after the download."""
    work = Path(work)
    (work / "runs").mkdir(parents=True, exist_ok=True)
    (work / "scores").mkdir(parents=True, exist_ok=True)
    if predict_manifest:
        (work / "runs" / f"{run_id}.json").write_text(json.dumps(
            {"schema": "run/1", "run_id": run_id, "kind": "predict", "system": system,
             "model": {"key": "base", "adapter_sha256": adapter_sha}}))
    metrics = {k: (v[0] / v[1] if v[1] else None) for k, v in counts.items()}
    doc = {"schema": "scores/1", "run_id": run_id, "system": system, "split": split, "n": 80, "metrics": metrics,
           "counts": counts, "by_family": {}, "scorer": "kit", "per_record": f"{system}-{split}-{run_id}.records.jsonl"}
    (work / "scores" / f"{system}-{split}-{run_id}.json").write_text(json.dumps(doc))
    return doc


def counts(joint, valid=(80, 80), abstain=(12, 12), healthy=(0, 8)):
    return {"joint_accuracy": list(joint), "valid_rate": list(valid), "abstention_rate": list(abstain),
            "healthy_false_positive_rate": list(healthy)}


class Backend(FakeTrainBackend):
    """The plain fake writes the same bytes for every adapter; real checkpoints differ, so each save here writes new bytes."""

    saves = 0

    def save_adapter(self, handle, folder):
        super().save_adapter(handle, folder)
        Backend.saves += 1
        (Path(folder) / "adapter_model.safetensors").write_bytes(f"fake adapter weights {Backend.saves}".encode())


class Trained(InTmp):
    """A fake run with validation passes at steps 0, 3, 6 and 8 (checkpoints 3, 6, 8)."""

    def setUp(self):
        super().setUp()
        _, self.summary = self.go(Backend())
        self.manifest_doc = self.manifest(self.summary)
        self.by_step = {c["step"]: c for c in self.manifest_doc["train"]["checkpoints"]}


class CheckpointsCarryTheirChecksum(Trained):
    def test_each_checkpoint_entry_and_file_holds_the_adapter_checksum(self):
        for step, entry in self.by_step.items():
            sha = train._sha256_file(Path(entry["path"]) / "adapter_model.safetensors")
            self.assertEqual(entry["adapter_sha256"], sha)
            saved = json.loads((Path(entry["path"]) / "checkpoint.json").read_text())
            self.assertEqual(saved["adapter_sha256"], sha)
            self.assertEqual(validate(saved, load_schema("checkpoint/1")), [])

    def test_a_resumed_run_keeps_the_checksums_of_earlier_checkpoints(self):
        with self.assertRaises(RuntimeError):
            self.go(Backend(crash_at=7), out=str(self.dir / "work2" / "adapter"))
        _, summary = self.go(Backend(), _resume="auto", out=str(self.dir / "work2" / "adapter"))
        entries = self.manifest(summary)["train"]["checkpoints"]
        self.assertTrue(all(e.get("adapter_sha256") for e in entries))


class StopLine(InTmp):
    def test_a_nan_loss_ends_the_log_with_a_stop_line(self):
        with self.assertRaises(train.TrainFailed):
            self.go(FakeTrainBackend(nan_at=5))
        path = next((self.work / "train-logs").glob("*.jsonl"))
        last = json.loads(path.read_text().splitlines()[-1])
        self.assertEqual((last["kind"], last["step"]), ("stop", 5))
        self.assertIn("loss", last["reason"])
        self.assertEqual(validate(last, load_schema("train-log/1")), [])

    def test_a_nan_validation_loss_ends_the_log_with_a_stop_line_at_that_step(self):
        with self.assertRaises(train.TrainFailed):
            self.go(FakeTrainBackend(val_nan_at=6))
        path = next((self.work / "train-logs").glob("*.jsonl"))
        last = json.loads(path.read_text().splitlines()[-1])
        self.assertEqual((last["kind"], last["step"]), ("stop", 6))
        self.assertIn("validation", last["reason"])


class Curve(Trained):
    def log_path(self):
        return self.work / "train-logs" / f"{self.summary['run_id']}.jsonl"

    def test_the_table_has_one_row_per_validation_pass_and_marks_the_lowest(self):
        doc = trainread.curve(self.log_path())
        self.assertEqual([r["step"] for r in doc["rows"]], [0, 3, 6, 8])
        self.assertIsNone(doc["rows"][0]["train_loss"])
        text = "\n".join(trainread.curve_lines(doc))
        self.assertIn("validation loss", text)
        marked = [l for l in text.splitlines() if "<- lowest" in l]
        self.assertEqual(len(marked), 1)
        lowest = min(doc["rows"], key=lambda r: r["val_loss"])
        self.assertTrue(marked[0].lstrip().startswith(str(lowest["step"])))

    def test_a_log_that_ended_on_a_nan_stop_says_at_which_step(self):
        out = self.dir / "work2" / "adapter"
        with self.assertRaises(train.TrainFailed):
            self.go(FakeTrainBackend(nan_at=5), out=str(out))
        path = next((self.dir / "work2" / "train-logs").glob("*.jsonl"))
        doc = trainread.curve(path)
        self.assertEqual(doc["stop"]["step"], 5)
        self.assertIn("step 5", "\n".join(trainread.curve_lines(doc)))
        self.assertIn("not a number", "\n".join(trainread.curve_lines(doc)))

    def test_a_log_with_nan_values_in_it_counts_as_a_nan_stop(self):
        path = self.dir / "probe.jsonl"
        path.write_text(
            '{"schema": "train-log/1", "run_id": "x", "kind": "val", "step": 0, "epoch": 1, "train_loss": null, "val_loss": 2.1}\n'
            '{"schema": "train-log/1", "run_id": "x", "kind": "val", "step": 100, "epoch": 1, "train_loss": 0.4, "val_loss": 0.38}\n'
            '{"schema": "train-log/1", "run_id": "x", "kind": "step", "step": 150, "epoch": 1, "loss": NaN}\n'
            '{"schema": "train-log/1", "run_id": "x", "kind": "val", "step": 200, "epoch": 1, "train_loss": NaN, "val_loss": NaN}\n')
        doc = trainread.curve(path)
        self.assertEqual(doc["stop"]["step"], 150)
        self.assertEqual(min((r for r in doc["rows"] if r["val_loss"] == r["val_loss"]), key=lambda r: r["val_loss"])["step"], 100)

    def test_the_cli_prints_every_file_and_exits_0(self):
        code, out, err = ft("train", "curve", str(self.log_path()), str(self.log_path()))
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count("<- lowest"), 2)

    def test_the_cli_exits_2_with_no_file(self):
        code, _, err = ft("train", "curve")
        self.assertEqual(code, 2)
        self.assertIn("train-logs", err)

    def test_the_cli_exits_2_for_a_missing_file(self):
        code, _, err = ft("train", "curve", str(self.dir / "none.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("none.jsonl", err)

    def test_the_cli_exits_2_when_no_file_has_a_validation_line(self):
        path = self.dir / "plain.jsonl"
        path.write_text('{"schema": "train-log/1", "run_id": "x", "kind": "step", "step": 1, "epoch": 1, "loss": 1.0}\n')
        code, _, err = ft("train", "curve", str(path))
        self.assertEqual(code, 2)
        self.assertIn("validation", err)


class CheckpointTable(Trained):
    def score(self, step, joint, run_id, **kw):
        return write_score(self.work, run_id, self.by_step[step]["adapter_sha256"], counts(joint, **kw))

    def rows(self):
        return trainread.checkpoint_tables(self.work)[0]["rows"]

    def test_one_row_per_checkpoint_not_scored_until_a_score_exists(self):
        rows = self.rows()
        self.assertEqual([r["step"] for r in rows], [3, 6, 8])
        self.assertTrue(all(r["score"] is None for r in rows))
        text = "\n".join(trainread.table_lines(trainread.checkpoint_tables(self.work)[0]))
        self.assertEqual(text.count("not scored"), 3)

    def test_a_score_joins_the_checkpoint_it_was_made_with(self):
        self.score(6, (45, 60), "20261229T100000-aaaa")
        rows = {r["step"]: r for r in self.rows()}
        self.assertIsNotNone(rows[6]["score"])
        self.assertIsNone(rows[3]["score"])
        text = "\n".join(trainread.table_lines(trainread.checkpoint_tables(self.work)[0]))
        self.assertIn("45 of 60", text)
        self.assertIn("80 of 80", text)
        self.assertIn("12 of 12", text)
        self.assertIn("0 of 8", text)

    def test_train_split_scores_are_not_joined(self):
        write_score(self.work, "20261229T100000-bbbb", self.by_step[6]["adapter_sha256"], counts((16, 16)), split="train")
        self.assertTrue(all(r["score"] is None for r in self.rows()))

    def test_the_join_survives_moving_the_files_to_another_folder(self):
        self.score(6, (45, 60), "20261229T100000-aaaa")
        moved = self.dir / "elsewhere"
        import shutil
        shutil.copytree(self.work / "runs", moved / "runs")
        shutil.copytree(self.work / "scores", moved / "scores")
        rows = {r["step"]: r for r in trainread.checkpoint_tables(moved)[0]["rows"]}
        self.assertIsNotNone(rows[6]["score"])

    def test_an_older_manifest_without_checkpoint_checksums_joins_the_last_checkpoint_only(self):
        path = Path(self.summary["manifest"])
        doc = json.loads(path.read_text())
        for c in doc["train"]["checkpoints"]:
            c.pop("adapter_sha256")
        path.write_text(json.dumps(doc))
        write_score(self.work, "20261229T100000-aaaa", doc["model"]["adapter_sha256"], counts((56, 60)))
        write_score(self.work, "20261229T100001-bbbb", "0" * 64, counts((40, 60)))
        rows = {r["step"]: r for r in self.rows()}
        self.assertIsNotNone(rows[8]["score"])
        self.assertIsNone(rows[3]["score"])
        self.assertIsNone(rows[6]["score"])

    def test_a_score_with_no_prediction_manifest_is_listed_as_not_joined(self):
        write_score(self.work, "20261229T100000-aaaa", "x", counts((1, 2)), predict_manifest=False)
        table = trainread.checkpoint_tables(self.work)[0]
        self.assertEqual(len(table["unjoined"]), 1)
        self.assertIn("could not be matched", "\n".join(trainread.table_lines(table)))

    def test_the_latest_of_two_scores_for_one_checkpoint_wins(self):
        self.score(6, (45, 60), "20261229T100000-aaaa")
        self.score(6, (50, 60), "20261229T110000-bbbb")
        rows = {r["step"]: r for r in self.rows()}
        self.assertEqual(rows[6]["score"]["counts"]["joint_accuracy"], [50, 60])

    def test_the_footer_names_the_lowest_loss_and_the_best_score(self):
        self.score(3, (55, 60), "20261229T100000-aaaa")
        self.score(6, (45, 60), "20261229T100001-bbbb")
        text = "\n".join(trainread.table_lines(trainread.checkpoint_tables(self.work)[0]))
        lowest = min(self.by_step.values(), key=lambda c: c["val_loss"])["step"]
        self.assertIn(f"lowest validation loss: step {lowest}", text)
        self.assertIn("highest joint accuracy: step 3 (55 of 60)", text)

    def test_the_cli_prints_the_table(self):
        self.score(6, (45, 60), "20261229T100000-aaaa")
        code, out, err = ft("train", "checkpoints", str(self.work))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("45 of 60", out)
        self.assertIn("not scored", out)

    def test_manifest_flag_prints_path_revision_hashes_seconds_and_memory(self):
        code, out, _ = ft("train", "checkpoints", str(self.work), "--manifest")
        self.assertEqual(code, 0)
        m = self.manifest_doc
        for text in (self.summary["manifest"], m["model"]["revision"], m["dataset"]["sha256"], m["dataset"]["validation"]["sha256"],
                     f"{m['timing']['wall_s']} seconds", f"{m['timing']['peak_memory_gb']} GB"):
            self.assertIn(text, out)

    def test_no_train_manifest_is_exit_2_in_words(self):
        empty = self.dir / "empty"
        (empty / "runs").mkdir(parents=True)
        code, _, err = ft("train", "checkpoints", str(empty))
        self.assertEqual(code, 2)
        self.assertIn("no training run manifest", err)
        code, _, err = ft("train", "checkpoints", str(self.dir / "nowhere"))
        self.assertEqual(code, 2)


class Pick(Trained):
    def write_pick(self, **changes):
        doc = {"schema": "checkpoint-pick/1", "step": 6, "metrics": ["joint_accuracy", "valid_rate"], "reason": "It scores best."}
        doc.update(changes)
        (self.work / "pick.json").write_text(json.dumps(doc))

    def problems(self):
        return check_dir(self.work)[1]

    def test_the_schema_accepts_a_filled_pick_and_names_the_metrics_of_the_scorer(self):
        schema = load_schema("checkpoint-pick/1")
        self.assertEqual(sorted(schema["properties"]["metrics"]["items"]["enum"]), sorted(TASK["metrics"]))
        doc = {"schema": "checkpoint-pick/1", "step": 6, "metrics": ["joint_accuracy"], "reason": "x"}
        self.assertEqual(validate(doc, schema), [])

    def test_the_schema_refuses_bad_picks(self):
        schema = load_schema("checkpoint-pick/1")
        base = {"schema": "checkpoint-pick/1", "step": 6, "metrics": ["joint_accuracy"], "reason": "x"}
        for change in ({"step": "6"}, {"step": 0}, {"metrics": []}, {"metrics": ["accuracy"]}, {"reason": ""}):
            self.assertTrue(validate({**base, **change}, schema), msg=str(change))

    def test_a_pick_for_a_scored_checkpoint_is_valid(self):
        write_score(self.work, "20261229T100000-aaaa", self.by_step[6]["adapter_sha256"], counts((45, 60)))
        self.write_pick(step=6)
        self.assertEqual([p for p in self.problems() if "pick.json" in p], [])

    def test_a_pick_for_a_checkpoint_with_no_score_is_invalid_and_says_what_to_do(self):
        write_score(self.work, "20261229T100000-aaaa", self.by_step[6]["adapter_sha256"], counts((45, 60)))
        self.write_pick(step=3)
        found = [p for p in self.problems() if "pick.json" in p]
        self.assertEqual(len(found), 1)
        self.assertIn("step 3", found[0])
        self.assertIn("6", found[0])  # the steps that were scored
        self.assertIn("ft predict", found[0])

    def test_the_starter_pick_is_reported_as_not_filled_in_yet(self):
        self.write_pick(step=None, metrics=[], reason="")
        found = [p for p in self.problems() if "pick.json" in p]
        self.assertEqual(len(found), 1)
        self.assertIn("not filled in yet", found[0])
        self.assertNotIn("must be", found[0])

    def test_a_half_filled_pick_still_says_what_is_left(self):
        self.write_pick(step=6, metrics=[], reason="")
        found = [p for p in self.problems() if "pick.json" in p]
        self.assertTrue(found)
        self.assertIn("not filled in yet", found[0])

    def test_a_pick_with_nothing_scored_at_all_says_to_score_first(self):
        self.write_pick(step=6)
        found = [p for p in self.problems() if "pick.json" in p]
        self.assertEqual(len(found), 1)
        self.assertIn("no checkpoint in", found[0])


class AdapterFolders(Trained):
    def test_the_library_file_in_an_adapter_folder_is_not_checked_but_other_files_are(self):
        folder = self.out / "step-3"
        self.assertTrue((folder / "adapter_config.json").is_file())
        self.assertTrue((folder / "adapter_model.safetensors").is_file())
        (self.work / "notes.json").write_text("{}")
        problems = check_dir(self.work)[1]
        self.assertFalse([p for p in problems if "adapter_config.json" in p], problems)
        self.assertTrue([p for p in problems if "notes.json" in p])
        (self.dir / "loose").mkdir()
        (self.dir / "loose" / "adapter_config.json").write_text("{}")
        self.assertTrue(check_dir(self.dir / "loose")[1])


class TaskAndPins(unittest.TestCase):
    def test_system_f1_answers_with_an_adapter_and_the_prompt_the_records_carry(self):
        self.assertEqual(TASK["systems"]["F1"], {"prompt": "contract-v1", "adapter": True})
        self.assertEqual(TASK["systems"]["F0"], {"prompt": "contract-v1", "adapter": True})

    def test_pins_hold_the_training_estimate_and_the_kit_reads_it(self):
        pins = json.loads((LABS / "pins.json").read_text())
        est = pins["gpu"]["train"]["estimate"]
        self.assertEqual(est, {"seconds_per_step": 3.6, "seconds_per_validation_record": 1.15, "adapter_mb_at_rank_16": 70,
                               "state_mb_at_rank_16": 140, "card": "Tesla T4"})
        self.assertEqual(train.estimate_constants(pins), {"seconds_per_step": 3.6, "seconds_per_validation_record": 1.15,
                                                          "adapter_mb": 70, "state_mb": 140, "card": "Tesla T4"})
        pins["gpu"]["train"]["estimate"]["seconds_per_step"] = 9.0
        self.assertEqual(train.estimate_constants(pins)["seconds_per_step"], 9.0)

    def test_the_makefile_has_a_train_target_that_resumes_on_request(self):
        text = (LABS / "Makefile").read_text()
        self.assertIn("train:", text)
        self.assertIn("--config $(M)/work/train.json", text)
        self.assertIn("--resume", text)
        self.assertIn("FT ?= uv run ft", text)


if __name__ == "__main__":
    unittest.main()
