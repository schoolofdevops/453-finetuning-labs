"""Tests for `ft train`, `ft adapter check` and `ft predict --adapter` (module 12). A fake backend stands in for the GPU."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train import CONFIG, FakeTrainBackend, make_records  # noqa: E402

from ftkit import cli  # noqa: E402
from ftkit.core import gpu  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402

LABS = Path(__file__).resolve().parents[2]
STARTER = LABS / "m12" / "starter"
SOLUTION = LABS / "m12" / "solution"


def run(*args, backend=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        if backend is not None:
            with mock.patch.object(gpu, "get_backend", return_value=backend):
                code = cli.main(list(args))
        else:
            code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


class InTmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.old = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, self.old)
        make_records("r.jsonl", 3)
        self.cfg = {**CONFIG, "records": "r.jsonl", "out": "work/adapter", "epochs": 2}
        Path("train.json").write_text(json.dumps(self.cfg))


class Plan(unittest.TestCase):
    def setUp(self):
        self.old = os.getcwd()
        os.chdir(LABS)
        self.addCleanup(os.chdir, self.old)

    def test_plan_with_the_solution_prints_the_exact_count_and_share(self):
        code, out, _ = run("train", "--config", "m12/starter/train.json", "--plan", "--impl", "m12/solution/lora.py")
        self.assertEqual(code, 0)
        self.assertIn("17,432,576", out)
        self.assertIn("1.00 percent", out)
        self.assertIn("16 records", out)

    def test_plan_with_a_lower_rank(self):
        code, out, _ = run("train", "--config", "m12/starter/train.json", "--plan", "--impl", "m12/solution/lora.py", "--rank", "8")
        self.assertEqual(code, 0)
        self.assertIn("8,716,288", out)

    def test_plan_with_the_starter_function_prints_zero(self):
        code, out, _ = run("train", "--config", "m12/starter/train.json", "--plan", "--impl", "m12/starter/lora.py")
        self.assertEqual(code, 0)
        self.assertIn("trainable weights at rank 16: 0", out)

    def test_plan_without_impl_uses_the_kits_count(self):
        code, out, _ = run("train", "--config", "m12/starter/train.json", "--plan")
        self.assertEqual(code, 0)
        self.assertIn("17,432,576", out)

    def test_plan_with_a_broken_impl_is_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "x.py").write_text("x = 1\n")
            code, _, err = run("train", "--config", "m12/starter/train.json", "--plan", "--impl", str(Path(d) / "x.py"))
        self.assertEqual(code, 2)
        self.assertIn("trainable_weights", err)

    def test_the_starter_config_validates(self):
        code, out, _ = run("check", "m12/starter")
        self.assertEqual(code, 0, out)


class NoGpu(InTmp):
    def test_train_needs_a_gpu(self):
        code, out, err = run("train", "--config", "train.json", backend=FakeTrainBackend(cuda=False))
        self.assertEqual(code, 2)
        self.assertIn("no CUDA GPU", err)
        self.assertNotIn("Traceback", err)
        self.assertFalse(Path("work").exists())

    def test_dry_run_needs_a_gpu(self):
        code, _, err = run("train", "--config", "train.json", "--dry-run", backend=FakeTrainBackend(cuda=False))
        self.assertEqual((code, "no CUDA GPU" in err), (2, True))

    def test_adapter_check_needs_a_gpu(self):
        code, _, err = run("adapter", "check", "--adapter", "a", "--bundle", "inc-7001", "--out", "work", backend=FakeTrainBackend(cuda=False))
        self.assertEqual((code, "no CUDA GPU" in err), (2, True))

    def test_predict_with_an_adapter_needs_a_gpu(self):
        code, _, err = run("predict", "--system", "F0", "--adapter", "x", "--split", "val", backend=FakeTrainBackend(cuda=False))
        self.assertEqual((code, "no CUDA GPU" in err), (2, True))

    def test_the_real_backend_on_this_machine_says_no_gpu(self):
        code, _, err = run("train", "--config", "train.json")
        self.assertEqual(code, 2)
        self.assertIn("no CUDA GPU", err)

    def test_bad_config_is_2(self):
        Path("bad.json").write_text("{}")
        code, _, err = run("train", "--config", "bad.json", backend=FakeTrainBackend())
        self.assertEqual(code, 2)
        self.assertIn("train-config/1", err)


class Run(InTmp):
    def test_a_run_exits_0_and_writes_files(self):
        code, out, err = run("train", "--config", "train.json", backend=FakeTrainBackend())
        self.assertEqual((code, err), (0, ""))
        self.assertIn("adapter", out)
        self.assertEqual(len(list(Path("work/runs").glob("*.json"))), 1)
        self.assertEqual(len(list(Path("work/train-logs").glob("*.jsonl"))), 1)

    def test_out_of_memory_is_exit_1_with_no_files(self):
        code, _, err = run("train", "--config", "train.json", backend=FakeTrainBackend(oom_at=2))
        self.assertEqual(code, 1)
        self.assertIn("gradient_checkpointing", err)
        self.assertNotIn("Traceback", err)
        self.assertFalse(Path("work").exists())

    def test_dry_run_writes_nothing(self):
        code, out, _ = run("train", "--config", "train.json", "--dry-run", backend=FakeTrainBackend())
        self.assertEqual(code, 0)
        self.assertIn("equals the formula", out)
        self.assertFalse(Path("work").exists())

    def test_show_labels_needs_no_gpu(self):
        code, out, _ = run("train", "--config", "train.json", "--show-labels", "inc-0001.diagnose", backend=FakeTrainBackend(cuda=False))
        self.assertEqual(code, 0)
        report = json.loads(Path("work/report/labels-inc-0001.diagnose.json").read_text())
        self.assertEqual(validate(report, load_schema("label-report/1")), [])
        self.assertIn("counted", out)

    def test_train_needs_a_mode(self):
        code, _, err = run("train", backend=FakeTrainBackend())
        self.assertEqual(code, 2)

    def test_report_names_missing_files(self):
        code, _, err = run("train", "report", "--work", "work")
        self.assertEqual(code, 2)
        self.assertIn("scores", err)

    def test_report_after_a_run(self):
        run("train", "--config", "train.json", backend=FakeTrainBackend())
        for split in ("train", "val"):
            Path("work/scores").mkdir(exist_ok=True)
            Path(f"work/scores/F0-{split}-x.json").write_text(json.dumps({"schema": "scores/1", "n": 3, "metrics": {"joint_accuracy": 0.5}}))
        code, out, _ = run("train", "report", "--work", "work")
        self.assertEqual(code, 0)
        doc = json.loads(Path("work/report/first-adapter.json").read_text())
        self.assertEqual(validate(doc, load_schema("adapter-report/1")), [])
        self.assertIn("unseen", out)


class Validation(InTmp):
    """Module 13: validation loss, checkpoints, resume, the NaN guard and the plan, from the command line."""

    def setUp(self):
        super().setUp()
        make_records("v.jsonl", 2, split="val")
        self.cfg = {**self.cfg, "val_records": "v.jsonl", "eval_every": 3, "grad_accum": 2}
        Path("train.json").write_text(json.dumps(self.cfg))

    def test_a_run_prints_a_line_per_validation_pass_and_writes_checkpoints(self):
        code, out, err = run("train", "--config", "train.json", backend=FakeTrainBackend())
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(sum(1 for l in out.splitlines() if "validation loss" in l), 3)
        self.assertTrue(Path("work/adapter/step-3/adapter_model.safetensors").is_file())
        (manifest,) = Path("work/runs").glob("*.json")
        self.assertEqual(len(json.loads(manifest.read_text())["train"]["checkpoints"]), 2)

    def test_resume_with_nothing_to_resume_from_is_exit_2_and_names_the_folder(self):
        code, _, err = run("train", "--config", "train.json", "--resume", backend=FakeTrainBackend())
        self.assertEqual(code, 2)
        self.assertIn("work/adapter", err)
        self.assertNotIn("Traceback", err)

    def test_resume_continues_an_interrupted_run(self):
        with self.assertRaises(RuntimeError):
            run("train", "--config", "train.json", backend=FakeTrainBackend(crash_at=5))
        code, out, err = run("train", "--config", "train.json", "--resume", backend=FakeTrainBackend())
        self.assertEqual((code, err), (0, ""))
        self.assertIn("resuming from", out)
        (manifest,) = Path("work/runs").glob("*.json")
        self.assertEqual(json.loads(manifest.read_text())["train"]["resumed_from"]["step"], 3)

    def test_resume_can_name_a_checkpoint_folder(self):
        with self.assertRaises(RuntimeError):
            run("train", "--config", "train.json", backend=FakeTrainBackend(crash_at=5))
        code, _, _ = run("train", "--config", "train.json", "--resume", "work/adapter/step-3", backend=FakeTrainBackend())
        self.assertEqual(code, 0)

    def test_a_nan_loss_is_exit_1_with_the_learning_rate_advice(self):
        code, _, err = run("train", "--config", "train.json", backend=FakeTrainBackend(nan_at=5))
        self.assertEqual(code, 1)
        self.assertIn("step 5", err)
        self.assertIn("learning rate", err)
        self.assertTrue(Path("work/adapter/step-3").is_dir())
        self.assertTrue(list(Path("work/train-logs").glob("*.jsonl")))

    def test_plan_prints_steps_updates_passes_checkpoints_and_the_estimate(self):
        code, out, _ = run("train", "--config", "train.json", "--plan")
        self.assertEqual(code, 0)
        for text in ("6 steps and 4 updates", "3 validation passes", "2 checkpoints", "Tesla T4", "MB of disk"):
            self.assertIn(text, out)

    def test_batch_size_two_is_exit_2_and_points_to_grad_accum(self):
        Path("train.json").write_text(json.dumps({**self.cfg, "batch_size": 2}))
        code, _, err = run("train", "--config", "train.json", "--plan")
        self.assertEqual(code, 2)
        self.assertIn("grad_accum", err)


class Adapter(InTmp):
    def make_adapter(self, backend):
        backend.save_adapter(None, "work/adapter")

    def test_adapter_check_exit_0_when_off_equals_base(self):
        backend = FakeTrainBackend()
        self.make_adapter(backend)
        code, out, err = run("adapter", "check", "--adapter", "work/adapter", "--bundle", "inc-7001", "--out", "work", backend=backend)
        self.assertEqual((code, err), (0, ""))
        doc = json.loads(Path("work/report/adapter-check.json").read_text())
        self.assertEqual(validate(doc, load_schema("adapter-check/1")), [])
        self.assertTrue(doc["off_equals_base"])
        self.assertIn("adapter off equals the base answer", out)

    def test_adapter_check_exit_1_when_off_differs(self):
        backend = FakeTrainBackend()
        self.make_adapter(backend)
        backend.generate_adapter_off = lambda *a, **k: {"text": "different"}
        code, out, _ = run("adapter", "check", "--adapter", "work/adapter", "--bundle", "inc-7001", "--out", "work", backend=backend)
        self.assertEqual(code, 1)

    def test_adapter_check_missing_adapter_is_2(self):
        code, _, err = run("adapter", "check", "--adapter", "nope", "--bundle", "inc-7001", "--out", "work", backend=FakeTrainBackend())
        self.assertEqual(code, 2)
        self.assertIn("adapter_model.safetensors", err)


class Predict(InTmp):
    def setUp(self):
        super().setUp()
        self.backend = FakeTrainBackend()
        self.backend.save_adapter(None, "work/adapter")
        rows = [json.loads(l) for l in (LABS / "m12" / "supplied" / "train-16.jsonl").read_text().splitlines()]
        keep = [r for r in rows if r["bundle_id"] in ("inc-0001", "inc-1061")]
        Path("two.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
        self.extra = str(LABS / "m12" / "supplied" / "bundles")

    def go(self, *extra, system="F0"):
        return run("predict", "--system", system, *extra, "--out", "work", "--module", "m12", backend=self.backend)

    def test_adapter_predictions_by_records_with_extra_bundles(self):
        code, out, err = self.go("--adapter", "work/adapter", "--records", "two.jsonl", "--bundles", self.extra)
        self.assertEqual((code, err), (0, ""))
        (pred,) = Path("work/predictions").glob("F0-train-*.jsonl")
        lines = [json.loads(l) for l in pred.read_text().splitlines()]
        self.assertEqual([l["record_id"] for l in lines], ["inc-0001.diagnose", "inc-1061.diagnose"])
        (manifest,) = Path("work/runs").glob("*.json")
        m = json.loads(manifest.read_text())
        self.assertEqual((m["kind"], m["system"], m["model"]["precision"]), ("predict", "F0", "nf4"))
        self.assertEqual(m["model"]["runtime"], "transformers 5.24.1")
        self.assertEqual(len(m["model"]["adapter_sha256"]), 64)
        self.assertEqual(m["device"]["class"], "cuda-gpu")
        self.assertEqual(m["prompt"]["id"], "contract-v1")
        self.assertEqual(m["dataset"]["split"], "train")
        self.assertIn(("load_adapter", "work/adapter"), self.backend.calls)

    def test_adapter_predictions_by_split_and_limit(self):
        code, _, err = self.go("--adapter", "work/adapter", "--split", "val", "--limit", "2")
        self.assertEqual((code, err), (0, ""))
        (pred,) = Path("work/predictions").glob("F0-val-*.jsonl")
        self.assertEqual(len(pred.read_text().splitlines()), 2)

    def test_a_system_with_an_adapter_needs_one(self):
        code, _, err = self.go("--split", "val")
        self.assertEqual(code, 2)
        self.assertIn("--adapter", err)

    def test_an_adapter_with_a_system_that_has_none_is_refused(self):
        code, _, err = self.go("--adapter", "work/adapter", "--split", "val", system="B0")
        self.assertEqual(code, 2)
        self.assertIn("B0", err)

    def test_say_the_split_or_the_records(self):
        code, _, err = self.go("--adapter", "work/adapter")
        self.assertEqual(code, 2)

    def test_eval_with_extra_bundles_scores_the_training_incidents(self):
        self.go("--adapter", "work/adapter", "--records", "two.jsonl", "--bundles", self.extra)
        (pred,) = Path("work/predictions").glob("F0-train-*.jsonl")
        code, _, err = run("eval", "--pred", str(pred), "--split", "train")
        self.assertEqual(code, 2)
        self.assertIn("inc-1061", err)
        code, out, err = run("eval", "--pred", str(pred), "--split", "train", "--bundles", self.extra)
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(list(Path("work/scores").glob("F0-train-*.json")))


class Help(unittest.TestCase):
    def test_new_options_are_listed(self):
        for argv, words in ((["eval", "--help"], ["--bundles"]), (["predict", "--help"], ["--adapter", "--records", "--bundles"]),
                            (["train", "--help"], ["--plan", "--dry-run", "--show-labels", "--config"])):
            code, out, _ = run(*argv)
            self.assertEqual(code, 0)
            for w in words:
                self.assertIn(w, out)


if __name__ == "__main__":
    unittest.main()
