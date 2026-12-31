"""Tests for ftkit.core.train (module 12). They run on the laptop: no PyTorch, a fake backend stands in for the GPU."""
import hashlib
import json
import pickle
import random
import sys
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError, gpu, train
from ftkit.core.schema import load_schema, validate

LABS = Path(__file__).resolve().parents[2]
PINS = json.loads((LABS / "pins.json").read_text())
CONFIG = {"schema": "train-config/1", "model": "base", "load": "nf4", "records": "r.jsonl", "out": "work/adapter",
          "adapter": {"r": 16, "alpha": 32, "dropout": 0.0,
                      "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
          "epochs": 3, "learning_rate": 0.0002, "batch_size": 1, "grad_accum": 1, "max_seq_len": 6144,
          "gradient_checkpointing": False, "seed": 453}


def make_records(path, n=4, split="train"):
    rows = []
    for i in range(n):
        rows.append({"schema": "record/1", "record_id": f"inc-{i:04d}.diagnose", "bundle_id": f"inc-{i:04d}", "blueprint_id": "bp",
                     "split": split, "kind": "diagnose",
                     "messages": [{"role": "system", "content": "sys prompt"}, {"role": "user", "content": "evidence " * (3 + i)},
                                  {"role": "assistant", "content": '{"verdict": "healthy"}'}],
                     "meta": {"prompt_id": "contract-v1"}})
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


class FakeTok:
    pass


class FakeTrainer:
    """Stands in for the GPU trainer. Loss depends only on the step number, so two runs can be compared exactly."""

    def __init__(self, backend, seed):
        self.b, self.rng, self.n, self.pending = backend, random.Random(seed), 0, 0

    def permutation(self, n):
        order = list(range(n))
        self.rng.shuffle(order)
        return order

    def step(self, prompt, answer, scale=1.0, update=True):
        self.n += 1
        if self.b.crash_at == self.n:
            raise RuntimeError("the session ended")
        if self.b.oom_at == self.n:
            raise gpu.OutOfMemory("fake")
        if self.b.nan_at == self.n:
            return float("nan")
        self.pending += 1
        self.b.scales.append(scale)
        if update:
            self.update()
        return 2.0 / (1 + 0.2 * self.n)

    def update(self):
        self.b.updates.append(self.pending)
        self.pending = 0

    def validation_loss(self, items):
        self.b.val_calls.append((self.n, len(items)))
        if self.b.val_nan_at == self.n:
            return float("nan")
        return self.b.val_losses.get(self.n, 1.0 / (1 + 0.1 * self.n))

    def save_state(self, folder, extra):
        Path(folder).mkdir(parents=True, exist_ok=True)
        with open(Path(folder) / "state.pt", "wb") as f:
            pickle.dump({"n": self.n, "rng": self.rng.getstate(), "extra": extra}, f)

    def load_state(self, folder):
        with open(Path(folder) / "state.pt", "rb") as f:
            state = pickle.load(f)
        self.n = state["n"]
        self.rng.setstate(state["rng"])
        return state["extra"]


class FakeTrainBackend:
    def __init__(self, cuda=True, trainable=None, oom_at=None, nan_at=None, crash_at=None, val_nan_at=None, val_losses=None):
        self.cuda, self.oom_at, self.nan_at, self.trainable, self.calls = cuda, oom_at, nan_at, trainable, []
        self.crash_at, self.val_nan_at, self.val_losses = crash_at, val_nan_at, val_losses or {}
        self.scales, self.updates, self.val_calls = [], [], []
        self.adapter_on = False
        self.layers = train.layers_from_pins(PINS, "base")

    def available(self):
        return self.cuda

    def device(self):
        return {"class": "cuda-gpu", "name": "Fake GPU", "memory_gb": 15.36}

    def versions(self):
        return {"python": "3.13.1", "torch": "2.14.1", "transformers": "5.24.1", "bitsandbytes": "0.51.0", "peft": "0.22.0"}

    def installed_version(self, name):
        return "1.0"

    def memory(self):
        return {"allocated_gb": 1.5, "reserved_gb": 2.0, "card_used_mib": 1600}

    def reset_peak(self):
        self.calls.append("reset_peak")

    def peak_allocated_gb(self):
        return 11.9

    def load_tokenizer(self, repo, revision):
        return FakeTok()

    def encode_record(self, tok, messages, template_kwargs):
        self.calls.append(("encode", template_kwargs))
        prompt = " ".join(m["content"] for m in messages[:-1]).split()
        return [len(w) for w in prompt], [len(w) for w in messages[-1]["content"].split()] + [99]

    def decode(self, tok, ids):
        return " ".join(f"t{i}" for i in ids)

    def load_train(self, repo, revision, load, compute_dtype):
        self.calls.append(("load_train", load, compute_dtype))
        h = FakeTok()
        h.tokenizer = FakeTok()
        return h

    def attach_adapter(self, handle, adapter, load, checkpointing):
        self.calls.append(("attach", load, checkpointing, adapter["r"]))
        handle.r = adapter["r"]
        return handle

    def parameter_counts(self, handle):
        real = self.trainable if self.trainable is not None else train.trainable_weights(self.layers, handle.r)
        return real, 1_738_007_552

    def make_trainer(self, handle, learning_rate, seed):
        self.calls.append(("trainer", learning_rate, seed))
        return FakeTrainer(self, seed)

    def save_adapter(self, handle, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "adapter_model.safetensors").write_bytes(b"fake adapter weights")
        (Path(folder) / "adapter_config.json").write_text("{}")

    def restore_adapter(self, handle, folder):
        self.calls.append(("restore_adapter", str(folder)))
        if not (Path(folder) / "adapter_model.safetensors").is_file():
            raise KitError(f"no adapter in {folder}")

    def load_adapter(self, handle, folder):
        self.calls.append(("load_adapter", str(folder)))
        self.adapter_on = True
        return handle

    def generate(self, handle, messages, template_kwargs, decoding):
        text = '{"verdict": "healthy"}' if not self.adapter_on else '{"verdict": "diagnosed", "cause_code": "x"}'
        return {"text": text, "tokens_in": 5, "tokens_out": 6, "prompt_tail": []}

    def generate_adapter_off(self, handle, messages, template_kwargs, decoding):
        self.calls.append("adapter_off")
        return {"text": '{"verdict": "healthy"}', "tokens_in": 5, "tokens_out": 6, "prompt_tail": []}


class InTmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cfg = {**CONFIG, "records": str(self.dir / "r.jsonl"), "out": str(self.dir / "work" / "adapter")}
        self.lines = []


class Formula(unittest.TestCase):
    def test_layers_from_pins_and_the_real_count(self):
        layers = train.layers_from_pins(PINS, "base")
        self.assertEqual(len(layers), 7)
        self.assertEqual(train.trainable_weights(layers, 16), 17_432_576)
        self.assertEqual(train.trainable_weights(layers, 8), 8_716_288)

    def test_only_the_named_target_modules_count(self):
        layers = train.layers_from_pins(PINS, "base", ["q_proj"])
        self.assertEqual(train.trainable_weights(layers, 16), 16 * (2048 + 2048) * 28)

    def test_unknown_target_module_is_refused(self):
        with self.assertRaises(KitError):
            train.layers_from_pins(PINS, "base", ["nope_proj"])

    def test_pins_hold_the_new_keys(self):
        self.assertEqual(PINS["gpu"]["train"]["compute_dtype"], "float16")
        self.assertEqual(PINS["gpu"]["bits"]["fp16"], 16)
        self.assertEqual(PINS["gpu"]["bits"]["nf4"], 4)
        self.assertEqual(PINS["models"]["base"]["lora_layers"]["blocks"], 28)

    def test_import_needs_no_torch(self):
        self.assertNotIn("torch", sys.modules)


class Config(InTmp):
    def write(self, **changes):
        doc = {**self.cfg, **changes}
        path = self.dir / "c.json"
        path.write_text(json.dumps(doc))
        return path

    def test_a_good_config_is_read_and_validates(self):
        cfg = train.read_config(self.write())
        self.assertEqual(cfg["adapter"]["r"], 16)
        self.assertEqual(validate(cfg, load_schema("train-config/1")), [])

    def test_missing_file_bad_json_wrong_schema_and_bad_values(self):
        with self.assertRaises(KitError):
            train.read_config(self.dir / "none.json")
        (self.dir / "bad.json").write_text("{")
        with self.assertRaises(KitError):
            train.read_config(self.dir / "bad.json")
        for changes in ({"load": "int8"}, {"epochs": 0}, {"schema": "other/1"}, {"batch_size": 2}):
            with self.assertRaises(KitError, msg=str(changes)):
                train.read_config(self.write(**changes))

    def test_a_missing_field_is_named(self):
        doc = {k: v for k, v in self.cfg.items() if k != "epochs"}
        path = self.dir / "c.json"
        path.write_text(json.dumps(doc))
        with self.assertRaises(KitError) as ctx:
            train.read_config(path)
        self.assertIn("epochs", str(ctx.exception))


class Training(InTmp):
    def go(self, backend=None, **changes):
        make_records(self.dir / "r.jsonl", 4)
        cfg = {**self.cfg, **changes}
        backend = backend or FakeTrainBackend()
        return backend, train.run_training(backend, cfg, PINS, say=self.lines.append)

    def test_labels_mask_the_prompt(self):
        self.assertEqual(train.labels([1, 2, 3], [7, 8]), [-100, -100, -100, 7, 8])

    def test_a_run_writes_adapter_manifest_and_log(self):
        backend, summary = self.go()
        work = self.dir / "work"
        self.assertTrue((work / "adapter" / "adapter_model.safetensors").is_file())
        (manifest_file,) = list((work / "runs").glob("*.json"))
        m = json.loads(manifest_file.read_text())
        self.assertEqual((m["schema"], m["kind"], m["evidence"]), ("run/1", "train", "measured"))
        self.assertEqual(manifest_file.stem, m["run_id"])
        t = m["train"]
        self.assertEqual((t["method"], t["load"], t["r"], t["alpha"], t["epochs"], t["steps"]), ("lora", "nf4", 16, 32, 3, 12))
        self.assertEqual(t["trainable_parameters"], 17_432_576)
        self.assertEqual(t["compute_dtype"], "float16")
        self.assertFalse(t["gradient_checkpointing"])
        self.assertEqual(len(t["checkpoints"]), 1)
        self.assertIsNone(t["checkpoints"][0]["val_loss"])
        self.assertEqual(t["checkpoints"][0]["step"], 12)
        sha = hashlib.sha256(b"fake adapter weights").hexdigest()
        self.assertEqual(m["model"]["adapter_sha256"], sha)
        self.assertEqual(m["device"]["class"], "cuda-gpu")
        self.assertEqual(m["dataset"]["dataset"], "r")
        self.assertEqual(m["dataset"]["split"], "train")
        self.assertEqual(m["dataset"]["sha256"], hashlib.sha256((self.dir / "r.jsonl").read_bytes()).hexdigest())
        self.assertEqual(m["prompt"]["id"], "contract-v1")
        self.assertEqual(m["timing"]["peak_memory_gb"], 11.9)
        self.assertIn("wall_s", m["timing"])
        self.assertEqual(summary["run_id"], m["run_id"])

    def test_the_log_has_a_line_per_step_and_per_epoch(self):
        _, summary = self.go()
        lines = [json.loads(l) for l in (self.dir / "work" / "train-logs" / f"{summary['run_id']}.jsonl").read_text().splitlines()]
        steps = [l for l in lines if l.get("kind") != "epoch"]
        epochs = [l for l in lines if l.get("kind") == "epoch"]
        self.assertEqual((len(steps), len(epochs)), (12, 3))
        for l in lines:
            self.assertEqual(validate(l, load_schema("train-log/1")), [])
        self.assertEqual([s["step"] for s in steps], list(range(1, 13)))
        self.assertLess(epochs[-1]["mean_loss"], epochs[0]["mean_loss"])
        self.assertEqual(sorted({s["record_id"] for s in steps}), [f"inc-{i:04d}.diagnose" for i in range(4)])

    def test_console_prints_three_steps_then_one_line_per_epoch_then_a_summary(self):
        self.go()
        text = "\n".join(self.lines)
        self.assertEqual(sum(1 for l in self.lines if l.startswith("step ")), 3)
        self.assertEqual(sum(1 for l in self.lines if l.startswith("epoch ")), 3)
        self.assertIn("12 steps", text)
        self.assertIn("peak", text)
        self.assertIn("adapter", text)

    def test_training_compute_type_comes_from_the_pins(self):
        backend, _ = self.go()
        self.assertIn(("load_train", "nf4", "float16"), backend.calls)
        self.assertIn(("trainer", 0.0002, 453), backend.calls)

    def test_template_kwargs_come_from_the_pins(self):
        backend, _ = self.go()
        self.assertIn(("encode", {"enable_thinking": False}), backend.calls)

    def test_out_of_memory_exits_without_files(self):
        with self.assertRaises(train.TrainFailed) as ctx:
            self.go(FakeTrainBackend(oom_at=2))
        msg = str(ctx.exception)
        self.assertIn("11.9", msg)
        self.assertIn("15.36", msg)
        self.assertIn('"gradient_checkpointing": true', msg)
        self.assertFalse((self.dir / "work").exists())

    def test_a_loss_that_is_not_a_number_fails_without_files(self):
        with self.assertRaises(train.TrainFailed):
            self.go(FakeTrainBackend(nan_at=3))
        self.assertFalse((self.dir / "work").exists())

    def test_a_long_record_is_refused_before_training(self):
        with self.assertRaises(KitError) as ctx:
            self.go(max_seq_len=10)
        self.assertIn("inc-0003.diagnose", str(ctx.exception))
        self.assertFalse((self.dir / "work").exists())

    def test_missing_records_file(self):
        with self.assertRaises(KitError):
            train.run_training(FakeTrainBackend(), self.cfg, PINS, say=print)


class Inspect(InTmp):
    def test_dry_run_matching_count(self):
        make_records(self.dir / "r.jsonl", 4)
        code = train.dry_run(FakeTrainBackend(), self.cfg, PINS, say=self.lines.append)
        text = "\n".join(self.lines)
        self.assertEqual(code, 0)
        self.assertIn("17,432,576", text)
        self.assertIn("equals the formula", text)
        self.assertIn("percent", text)
        self.assertFalse((self.dir / "work").exists())

    def test_dry_run_says_when_the_count_differs(self):
        make_records(self.dir / "r.jsonl", 4)
        train.dry_run(FakeTrainBackend(trainable=17_000_000), self.cfg, PINS, say=self.lines.append)
        self.assertIn("differs from the formula", "\n".join(self.lines))

    def test_show_labels_writes_a_report(self):
        make_records(self.dir / "r.jsonl", 4)
        doc = train.show_labels(FakeTrainBackend(), self.cfg, PINS, "inc-0001.diagnose", say=self.lines.append)
        self.assertEqual(validate(doc, load_schema("label-report/1")), [])
        self.assertEqual(doc["ignored_tokens"] + doc["counted_tokens"], doc["total_tokens"])
        self.assertTrue((self.dir / "work" / "report" / "labels-inc-0001.diagnose.json").is_file())
        with self.assertRaises(KitError):
            train.show_labels(FakeTrainBackend(), self.cfg, PINS, "inc-9999.diagnose", say=print)

    def test_plan_lines_name_layers_count_and_share(self):
        make_records(self.dir / "r.jsonl", 4)
        lines = train.plan_lines(self.cfg, PINS, train.trainable_weights, r=None)
        text = "\n".join(lines)
        self.assertIn("17,432,576", text)
        self.assertIn("1.00 percent", text)
        self.assertIn("q_proj", text)
        self.assertIn("4 records", text)
        self.assertIn("8,716,288", "\n".join(train.plan_lines(self.cfg, PINS, train.trainable_weights, r=8)))
        self.assertIn("0 ", "\n".join(train.plan_lines(self.cfg, PINS, lambda layers, r: 0, r=None)).split("trainable")[1])


class Check(InTmp):
    MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    def test_adapter_check_compares_three_answers(self):
        backend = FakeTrainBackend()
        make_records(self.dir / "r.jsonl", 1)
        adapter = self.dir / "adapter"
        backend.save_adapter(None, adapter)
        doc = train.adapter_check(backend, PINS, adapter, "inc-7001", self.MESSAGES, lambda raw: {"verdict": "x", "cause_code": None, "valid": True})
        self.assertEqual(validate(doc, load_schema("adapter-check/1")), [])
        self.assertTrue(doc["off_equals_base"])
        self.assertTrue(doc["on_differs_from_base"])
        self.assertEqual(doc["adapter_sha256"], hashlib.sha256(b"fake adapter weights").hexdigest())
        self.assertEqual(doc["device"]["class"], "cuda-gpu")

    def test_report_reads_runs_and_scores(self):
        work = self.dir / "work"
        for sub in ("runs", "scores", "predictions"):
            (work / sub).mkdir(parents=True)
        make_records(self.dir / "r.jsonl", 2)
        _, summary = Training.go(self, FakeTrainBackend())
        for split in ("train", "val"):
            (work / "scores" / f"F0-{split}-20261228T000000-abcd.json").write_text(json.dumps(
                {"schema": "scores/1", "run_id": "x", "system": "F0", "split": split, "n": 2,
                 "metrics": {"joint_accuracy": 1.0 if split == "train" else 0.5, "valid_rate": 1.0}, "counts": {}}))
            (work / "predictions" / f"F0-{split}-20261228T000000-abcd.jsonl").write_text("")
        doc = train.build_report(work, lambda bundle_id: None)
        self.assertEqual(validate(doc, load_schema("adapter-report/1")), [])
        self.assertEqual(len(doc["runs"]), 1)
        self.assertEqual(doc["runs"][0]["steps"], 12)
        self.assertEqual(doc["seen"]["joint_accuracy"], 1.0)
        self.assertEqual(doc["unseen"]["joint_accuracy"], 0.5)
        self.assertEqual(doc["evidence"], "measured")
        self.assertIn("seen", "\n".join(train.report_lines(doc)))

    def test_report_missing_files_are_named(self):
        (self.dir / "work").mkdir()
        with self.assertRaises(KitError) as ctx:
            train.build_report(self.dir / "work", lambda b: None)
        self.assertIn("scores", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
