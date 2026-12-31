"""Tests for the module 13 additions to `ft train`: validation loss, checkpoints, resume, accumulation, the NaN guard, the plan.

They run on the laptop: the fake backend in test_train.py stands in for the GPU. Nothing here shows the real GPU loop works.
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train import CONFIG, PINS, FakeTrainBackend, make_records  # noqa: E402

from ftkit.core import KitError, check, train  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402


class InTmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        make_records(self.dir / "r.jsonl", 4)
        make_records(self.dir / "v.jsonl", 3, split="val")
        self.cfg = {**CONFIG, "records": str(self.dir / "r.jsonl"), "out": str(self.dir / "work" / "adapter"),
                    "epochs": 2, "val_records": str(self.dir / "v.jsonl"), "eval_every": 3}
        self.out = self.dir / "work" / "adapter"
        self.work = self.dir / "work"
        self.lines = []

    def go(self, backend=None, _resume=None, **changes):
        cfg = {**self.cfg, **changes}
        for key in [k for k, v in cfg.items() if v is None]:
            del cfg[key]
        backend = backend or FakeTrainBackend()
        return backend, train.run_training(backend, cfg, PINS, say=self.lines.append, resume=_resume)

    def manifest(self, summary):
        return json.loads(Path(summary["manifest"]).read_text())

    def log(self, summary):
        path = self.work / "train-logs" / f"{summary['run_id']}.jsonl"
        return [json.loads(l) for l in path.read_text().splitlines()]


class Config(InTmp):
    def write(self, **changes):
        path = self.dir / "c.json"
        path.write_text(json.dumps({**self.cfg, **changes}))
        return path

    def test_validation_keys_are_accepted_and_valid(self):
        cfg = train.read_config(self.write(val_limit=2, max_steps=5, grad_accum=4))
        self.assertEqual((cfg["eval_every"], cfg["val_limit"], cfg["max_steps"], cfg["grad_accum"]), (3, 2, 5, 4))
        self.assertEqual(validate(cfg, load_schema("train-config/1")), [])

    def test_a_config_without_the_new_keys_is_still_valid(self):
        doc = {k: v for k, v in self.cfg.items() if k not in ("val_records", "eval_every")}
        path = self.dir / "old.json"
        path.write_text(json.dumps(doc))
        self.assertEqual(train.read_config(path)["epochs"], 2)

    def test_val_records_and_eval_every_come_as_a_pair(self):
        for missing in ("val_records", "eval_every"):
            doc = {k: v for k, v in self.cfg.items() if k != missing}
            path = self.dir / "half.json"
            path.write_text(json.dumps(doc))
            with self.assertRaises(KitError) as ctx:
                train.read_config(path)
            self.assertIn("val_records", str(ctx.exception))
            self.assertIn("eval_every", str(ctx.exception))

    def test_val_limit_needs_val_records(self):
        doc = {k: v for k, v in self.cfg.items() if k not in ("val_records", "eval_every")}
        doc["val_limit"] = 2
        path = self.dir / "lim.json"
        path.write_text(json.dumps(doc))
        with self.assertRaises(KitError) as ctx:
            train.read_config(path)
        self.assertIn("val_limit", str(ctx.exception))

    def test_bad_values_are_refused(self):
        for changes in ({"eval_every": 0}, {"max_steps": 0}, {"val_limit": 0}, {"grad_accum": 0}):
            with self.assertRaises(KitError, msg=str(changes)):
                train.read_config(self.write(**changes))

    def test_batch_size_stays_one_and_the_message_points_to_grad_accum(self):
        with self.assertRaises(KitError) as ctx:
            train.read_config(self.write(batch_size=2))
        self.assertIn("batch_size", str(ctx.exception))
        self.assertIn("grad_accum", str(ctx.exception))
        for word in ("rung", "spine", "shape"):
            self.assertNotIn(word, str(ctx.exception))


class Schedule(unittest.TestCase):
    def test_plain_run(self):
        s = train.schedule(4, 3, 1)
        self.assertEqual((s["steps"], s["updates"], s["val_passes"], s["checkpoints"]), (12, 12, 0, 1))

    def test_accumulation_updates_every_n_records_and_at_the_end_of_an_epoch(self):
        self.assertEqual(train.schedule(4, 2, 3)["updates"], 4)

    def test_max_steps_stops_early_and_flushes(self):
        s = train.schedule(4, 2, 3, max_steps=5)
        self.assertEqual((s["steps"], s["updates"]), (5, 3))

    def test_validation_points(self):
        s = train.schedule(4, 2, 1, eval_every=3)
        self.assertEqual((s["steps"], s["val_passes"], s["checkpoints"]), (8, 4, 3))
        self.assertEqual(s["eval_steps"], [3, 6, 8])
        s = train.schedule(4, 2, 1, eval_every=4)
        self.assertEqual((s["val_passes"], s["checkpoints"], s["eval_steps"]), (3, 2, [4, 8]))

    def test_a_validation_pass_inside_a_group_forces_an_update(self):
        # one epoch of 8, groups of 4: updates at 4 and 8 without validation; with passes at 3, 6 and 8: at 3, 6 and 8
        self.assertEqual(train.schedule(8, 1, 4)["updates"], 2)
        self.assertEqual(train.schedule(8, 1, 4, eval_every=3)["updates"], 3)


class Flush(unittest.TestCase):
    def test_say_flushes_each_line(self):
        class Stream(io.StringIO):
            flushes = 0

            def flush(self):
                Stream.flushes += 1
                super().flush()
        stream = Stream()
        with contextlib.redirect_stdout(stream):
            train._say("step 1")
            train._say("step 2")
        self.assertEqual(Stream.flushes, 2)
        self.assertEqual(stream.getvalue(), "step 1\nstep 2\n")


class Validation(InTmp):
    def test_passes_run_at_step_0_every_n_steps_and_at_the_last_step(self):
        backend, _ = self.go()
        self.assertEqual([step for step, _ in backend.val_calls], [0, 3, 6, 8])
        self.assertEqual({n for _, n in backend.val_calls}, {3})

    def test_val_limit_uses_the_first_records_only(self):
        backend, _ = self.go(val_limit=2)
        self.assertEqual({n for _, n in backend.val_calls}, {2})

    def test_the_log_has_one_line_per_pass(self):
        _, summary = self.go()
        lines = self.log(summary)
        for l in lines:
            self.assertEqual(validate(l, load_schema("train-log/1")), [], msg=str(l))
        vals = [l for l in lines if l["kind"] == "val"]
        self.assertEqual([v["step"] for v in vals], [0, 3, 6, 8])
        self.assertIsNone(vals[0]["train_loss"])
        steps = [l for l in lines if l["kind"] == "step"]
        self.assertAlmostEqual(vals[1]["train_loss"], sum(s["loss"] for s in steps[:3]) / 3, places=4)
        self.assertAlmostEqual(vals[2]["train_loss"], sum(s["loss"] for s in steps[3:6]) / 3, places=4)
        self.assertAlmostEqual(vals[1]["val_loss"], 1 / 1.3, places=4)
        self.assertIn("seconds", vals[1])
        self.assertEqual(lines[0]["kind"], "val")

    def test_the_screen_shows_each_pass(self):
        self.go()
        passes = [l for l in self.lines if "validation loss" in l]
        self.assertEqual(len(passes), 4)
        self.assertTrue(passes[0].startswith("step 0"))
        self.assertIn("train loss", passes[1])

    def test_a_validation_record_over_max_seq_len_is_refused_before_training(self):
        make_records(self.dir / "r.jsonl", 4)
        with self.assertRaises(KitError):
            self.go(max_seq_len=10)
        self.assertFalse(self.work.exists())

    def test_missing_validation_file_is_a_kit_error(self):
        with self.assertRaises(KitError) as ctx:
            self.go(val_records=str(self.dir / "none.jsonl"))
        self.assertIn("none.jsonl", str(ctx.exception))

    def test_without_val_records_nothing_changes(self):
        backend, summary = self.go(val_records=None, eval_every=None)
        self.assertEqual(backend.val_calls, [])
        m = self.manifest(summary)
        self.assertEqual(len(m["train"]["checkpoints"]), 1)
        self.assertIsNone(m["train"]["checkpoints"][0]["val_loss"])
        self.assertEqual(m["train"]["checkpoints"][0]["path"], str(self.out))
        self.assertTrue((self.out / "adapter_model.safetensors").is_file())
        self.assertEqual(list(self.out.glob("step-*")), [])
        self.assertNotIn("validation", m["dataset"])
        self.assertNotIn("resumed_from", m["train"])
        self.assertTrue(all(l["kind"] != "val" for l in self.log(summary)))


class Checkpoints(InTmp):
    def test_an_adapter_is_saved_at_each_pass_after_step_0(self):
        self.go()
        for step in (3, 6, 8):
            self.assertTrue((self.out / f"step-{step}" / "adapter_model.safetensors").is_file(), step)
        self.assertFalse((self.out / "step-0").exists())

    def test_only_the_latest_checkpoint_keeps_its_state(self):
        self.go()
        self.assertFalse((self.out / "step-3" / "state.pt").exists())
        self.assertFalse((self.out / "step-6" / "state.pt").exists())
        self.assertTrue((self.out / "step-8" / "state.pt").is_file())

    def test_the_manifest_lists_every_checkpoint_with_both_losses(self):
        _, summary = self.go()
        t = self.manifest(summary)["train"]
        self.assertEqual([c["step"] for c in t["checkpoints"]], [3, 6, 8])
        self.assertEqual([c["path"] for c in t["checkpoints"]], [str(self.out / f"step-{s}") for s in (3, 6, 8)])
        for c in t["checkpoints"]:
            self.assertIsInstance(c["val_loss"], float)
            self.assertIsInstance(c["train_loss"], float)
        self.assertAlmostEqual(t["checkpoints"][0]["val_loss"], 1 / 1.3, places=4)
        self.assertEqual(t["steps"], 8)

    def test_the_manifest_adapter_hash_is_the_last_checkpoints(self):
        _, summary = self.go()
        self.assertEqual(self.manifest(summary)["model"]["adapter_sha256"], hashlib.sha256(b"fake adapter weights").hexdigest())

    def test_each_checkpoint_folder_says_its_losses(self):
        self.go()
        doc = json.loads((self.out / "step-6" / "checkpoint.json").read_text())
        self.assertEqual(validate(doc, load_schema("checkpoint/1")), [])
        self.assertEqual(doc["step"], 6)

    def test_the_manifest_records_time_memory_and_both_dataset_hashes(self):
        _, summary = self.go()
        m = self.manifest(summary)
        self.assertIn("wall_s", m["timing"])
        self.assertEqual(m["timing"]["peak_memory_gb"], 11.9)
        self.assertEqual(m["dataset"]["sha256"], hashlib.sha256((self.dir / "r.jsonl").read_bytes()).hexdigest())
        self.assertEqual(m["dataset"]["validation"]["sha256"], hashlib.sha256((self.dir / "v.jsonl").read_bytes()).hexdigest())
        self.assertEqual(m["dataset"]["validation"]["records"], 3)

    def test_a_fresh_run_refuses_a_folder_that_already_holds_checkpoints(self):
        self.go()
        with self.assertRaises(KitError) as ctx:
            self.go()
        self.assertIn("--resume", str(ctx.exception))
        self.assertIn(str(self.out), str(ctx.exception))

    def test_the_log_files_pass_ft_check(self):
        self.go()
        count, problems = check.check_dir(self.work / "train-logs")
        self.assertEqual((count, problems), (1, []))


class Accumulation(InTmp):
    def test_updates_every_n_records_and_at_the_end_of_an_epoch(self):
        backend, summary = self.go(val_records=None, eval_every=None, grad_accum=3)
        self.assertEqual(backend.updates, [3, 1, 3, 1])
        self.assertEqual(set(backend.scales), {1 / 3})
        t = self.manifest(summary)["train"]
        self.assertEqual((t["steps"], t["updates"], t["grad_accum"]), (8, 4, 3))

    def test_without_accumulation_every_step_updates_with_scale_one(self):
        backend, summary = self.go(val_records=None, eval_every=None)
        self.assertEqual(backend.updates, [1] * 8)
        self.assertEqual(set(backend.scales), {1.0})
        self.assertEqual(self.manifest(summary)["train"]["updates"], 8)

    def test_a_validation_pass_applies_the_gradients_gathered_so_far(self):
        backend, _ = self.go(grad_accum=4, eval_every=3)
        self.assertEqual(backend.updates, [3, 1, 2, 2])


class MaxSteps(InTmp):
    def test_the_run_stops_after_n_steps_with_a_final_checkpoint(self):
        _, summary = self.go(max_steps=5)
        m = self.manifest(summary)
        self.assertEqual(m["train"]["steps"], 5)
        self.assertEqual([c["step"] for c in m["train"]["checkpoints"]], [3, 5])
        steps = [l for l in self.log(summary) if l["kind"] == "step"]
        self.assertEqual(len(steps), 5)
        epochs = [l for l in self.log(summary) if l["kind"] == "epoch"]
        self.assertEqual([e["epoch"] for e in epochs], [1, 2])


class NanGuard(InTmp):
    def test_a_nan_loss_stops_the_run_and_keeps_the_log_and_earlier_checkpoints(self):
        with self.assertRaises(train.TrainFailed) as ctx:
            self.go(FakeTrainBackend(nan_at=5))
        msg = str(ctx.exception)
        self.assertIn("step 5", msg)
        self.assertIn("learning rate", msg)
        self.assertTrue((self.out / "step-3" / "adapter_model.safetensors").is_file())
        self.assertFalse((self.out / "step-5").exists())
        self.assertFalse((self.out / "step-6").exists())
        self.assertFalse((self.work / "runs").exists())
        (log_file,) = (self.work / "train-logs").glob("*.jsonl")
        lines = [json.loads(l) for l in log_file.read_text().splitlines()]
        self.assertEqual([l["step"] for l in lines if l["kind"] == "step"], [1, 2, 3, 4])
        self.assertEqual([l["step"] for l in lines if l["kind"] == "val"], [0, 3])

    def test_a_nan_validation_loss_stops_without_a_checkpoint(self):
        with self.assertRaises(train.TrainFailed) as ctx:
            self.go(FakeTrainBackend(val_nan_at=6))
        self.assertIn("step 6", str(ctx.exception))
        self.assertIn("learning rate", str(ctx.exception))
        self.assertTrue((self.out / "step-3").is_dir())
        self.assertFalse((self.out / "step-6").exists())

    def test_without_validation_a_nan_loss_still_writes_nothing(self):
        with self.assertRaises(train.TrainFailed):
            self.go(FakeTrainBackend(nan_at=3), val_records=None, eval_every=None)
        self.assertFalse(self.work.exists())


class Resume(InTmp):
    def reference(self):
        """An uninterrupted run with the same config in its own folder: its manifest and its log."""
        cfg = {**self.cfg, "out": str(self.dir / "ref" / "work" / "adapter")}
        summary = train.run_training(FakeTrainBackend(), cfg, PINS, say=lambda s: None)
        path = self.dir / "ref" / "work" / "train-logs" / f"{summary['run_id']}.jsonl"
        return json.loads(Path(summary["manifest"]).read_text()), [json.loads(l) for l in path.read_text().splitlines()]

    def interrupt(self, crash_at=5, **changes):
        with self.assertRaises(RuntimeError):
            self.go(FakeTrainBackend(crash_at=crash_at), **changes)

    def first_log(self):
        return [json.loads(l) for f in (self.work / "train-logs").glob("*.jsonl") for l in f.read_text().splitlines()]

    def test_a_resumed_run_reaches_the_same_last_step_in_the_same_record_order(self):
        ref_manifest, ref_log = self.reference()
        self.interrupt()
        first = self.first_log()
        backend, summary = self.go(_resume="auto")
        after = [l for l in self.log(summary) if l["kind"] == "step"]
        before = [l for l in first if l["kind"] == "step" and l["step"] <= 3]
        got = [(l["step"], l["record_id"], l["loss"]) for l in before + after]
        want = [(l["step"], l["record_id"], l["loss"]) for l in ref_log if l["kind"] == "step"]
        self.assertEqual(got, want)
        self.assertEqual(after[0]["step"], 4)
        m = self.manifest(summary)
        self.assertEqual(m["train"]["steps"], ref_manifest["train"]["steps"])
        self.assertEqual(m["train"]["resumed_from"], {"step": 3, "path": str(self.out / "step-3")})
        self.assertEqual([c["step"] for c in m["train"]["checkpoints"]], [3, 6, 8])
        self.assertIsInstance(m["train"]["checkpoints"][0]["val_loss"], float)
        self.assertIn(("restore_adapter", str(self.out / "step-3")), backend.calls)

    def test_epoch_means_carry_over(self):
        _, ref_log = self.reference()
        self.interrupt()
        _, summary = self.go(_resume="auto")
        want = [l["mean_loss"] for l in ref_log if l["kind"] == "epoch"]
        got = [l["mean_loss"] for l in self.log(summary) if l["kind"] == "epoch"]
        self.assertEqual(got, want)

    def test_resume_names_a_folder(self):
        self.interrupt()
        _, summary = self.go(_resume=str(self.out / "step-3"))
        self.assertEqual(self.manifest(summary)["train"]["resumed_from"]["step"], 3)

    def test_resume_picks_the_latest_checkpoint_that_still_has_state(self):
        self.interrupt(crash_at=7)
        self.assertFalse((self.out / "step-3" / "state.pt").exists())
        _, summary = self.go(_resume="auto")
        self.assertEqual(self.manifest(summary)["train"]["resumed_from"]["step"], 6)

    def test_the_resumed_run_has_its_own_manifest_and_log(self):
        self.interrupt()
        _, summary = self.go(_resume="auto")
        self.assertEqual(len(list((self.work / "runs").glob("*.json"))), 1)
        self.assertEqual(len(list((self.work / "train-logs").glob("*.jsonl"))), 2)
        self.assertEqual(self.manifest(summary)["run_id"], summary["run_id"])

    def test_nothing_to_resume_names_the_folder(self):
        with self.assertRaises(KitError) as ctx:
            self.go(_resume="auto")
        self.assertIn(str(self.out), str(ctx.exception))

    def test_a_checkpoint_without_state_cannot_be_resumed(self):
        self.go()
        (self.out / "step-8" / "state.pt").unlink()
        with self.assertRaises(KitError) as ctx:
            self.go(_resume="auto")
        self.assertIn(str(self.out), str(ctx.exception))

    def test_a_named_folder_without_state_is_refused(self):
        self.go()
        with self.assertRaises(KitError) as ctx:
            self.go(_resume=str(self.out / "step-3"))
        self.assertIn("step-3", str(ctx.exception))

    def test_resuming_the_last_step_has_nothing_left_to_do(self):
        self.go()
        with self.assertRaises(KitError) as ctx:
            self.go(_resume="auto")
        self.assertIn("last step", str(ctx.exception))

    def test_changed_records_are_refused(self):
        self.interrupt()
        make_records(self.dir / "r.jsonl", 5)
        with self.assertRaises(KitError) as ctx:
            self.go(_resume="auto")
        self.assertIn("records", str(ctx.exception))

    def test_resume_works_with_accumulation(self):
        self.cfg["grad_accum"] = 2
        _, ref_log = self.reference()
        self.interrupt()
        _, summary = self.go(_resume="auto")
        self.assertEqual([l["record_id"] for l in self.log(summary) if l["kind"] == "step"],
                         [l["record_id"] for l in ref_log if l["kind"] == "step"][3:])
        self.assertEqual(self.manifest(summary)["train"]["steps"], 8)


class Plan(InTmp):
    def text(self, cfg=None, pins=PINS, r=None):
        return "\n".join(train.plan_lines(cfg or self.cfg, pins, train.trainable_weights, r=r))

    def test_the_plan_counts_steps_updates_passes_and_checkpoints(self):
        text = self.text()
        self.assertIn("8 steps", text)
        self.assertIn("8 updates", text)
        self.assertIn("4 validation passes", text)
        self.assertIn("3 checkpoints", text)

    def test_the_plan_counts_updates_with_accumulation(self):
        self.assertIn("4 updates", self.text({**self.cfg, "grad_accum": 3, "eval_every": 8}))

    def test_the_plan_estimates_minutes_and_disk_and_says_where_they_were_measured(self):
        text = self.text()
        # 8 steps x 3.6 s + 4 passes x 3 records x 1.15 s = 42.6 s; 3 x 70 MB + 140 MB state = 350 MB
        self.assertIn("0.7 minutes", text)
        self.assertIn("350 MB", text)
        self.assertIn("Tesla T4", text)

    def test_the_estimate_scales_with_the_rank(self):
        self.assertIn("175 MB", self.text(r=8))

    def test_a_run_without_validation_has_one_checkpoint_and_no_state(self):
        cfg = {k: v for k, v in self.cfg.items() if k not in ("val_records", "eval_every")}
        text = self.text(cfg)
        self.assertIn("0 validation passes", text)
        self.assertIn("1 checkpoint", text)
        self.assertIn("70 MB", text)

    def test_the_constants_come_from_pins_when_they_are_there(self):
        pins = json.loads(json.dumps(PINS))
        pins["gpu"]["train"]["estimate"] = {"seconds_per_step": 60, "seconds_per_validation_record": 0,
                                            "adapter_mb_at_rank_16": 10, "state_mb_at_rank_16": 20, "card": "Test card"}
        text = self.text(pins=pins)
        self.assertIn("8.0 minutes", text)
        self.assertIn("50 MB", text)
        self.assertIn("Test card", text)

    def test_missing_records_file_does_not_stop_the_plan(self):
        text = self.text({**self.cfg, "records": str(self.dir / "none.jsonl")})
        self.assertIn("file not found", text)
        self.assertIn("cannot", text)

    def test_dry_run_prints_the_same_numbers(self):
        train.dry_run(FakeTrainBackend(), self.cfg, PINS, say=self.lines.append)
        text = "\n".join(self.lines)
        self.assertIn("4 validation passes", text)
        self.assertIn("350 MB", text)


class RealBackendShape(unittest.TestCase):
    """The real trainer cannot run on the laptop. This only checks that it offers what the loop calls, with the same signatures as the fake."""

    def test_the_real_trainer_and_backend_offer_what_the_loop_calls(self):
        import inspect
        from test_train import FakeTrainer
        from ftkit.core import gpu
        for name in ("permutation", "step", "update", "validation_loss", "save_state", "load_state"):
            real, fake = getattr(gpu._Trainer, name, None), getattr(FakeTrainer, name)
            self.assertIsNotNone(real, name)
            self.assertEqual(self.shape(real), self.shape(fake), name)
        self.assertEqual(self.shape(gpu.TorchBackend.restore_adapter), self.shape(FakeTrainBackend.restore_adapter))

    @staticmethod
    def shape(function):
        import inspect
        params = inspect.signature(function).parameters.values()
        return len(params), [p.name for p in params if p.default is not p.empty]


class CheckpointSchema(unittest.TestCase):
    def test_checkpoint_needs_its_step(self):
        schema = load_schema("checkpoint/1")
        self.assertEqual(validate({"schema": "checkpoint/1", "step": 3, "train_loss": 0.5, "val_loss": 0.4}, schema), [])
        self.assertNotEqual(validate({"schema": "checkpoint/1", "train_loss": 0.5}, schema), [])


if __name__ == "__main__":
    unittest.main()


class UpdateWording(unittest.TestCase):
    """The plan says every moment an update happens, so the printed count can be worked out by hand."""

    CFG = {"grad_accum": 8, "epochs": 1, "val_records": "v.jsonl", "eval_every": 100}

    def test_with_validation_the_line_names_the_validation_pass(self):
        first = train.schedule_lines(self.CFG, {}, 600, 80, 16)[0]
        self.assertIn("78 updates", first)
        self.assertIn("one update every 8 records, before each validation pass and at the end of an epoch", first)

    def test_without_validation_it_does_not(self):
        cfg = {"grad_accum": 8, "epochs": 1}
        first = train.schedule_lines(cfg, {}, 600, None, 16)[0]
        self.assertIn("75 updates (one update every 8 records and at the end of an epoch)", first)
