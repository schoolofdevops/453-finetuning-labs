"""Tests for ftkit.core.gpu (module 11). They run on the laptop: no PyTorch, a fake backend stands in for the GPU."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError, gpu
from ftkit.core.schema import load_schema, validate

PARTS = [
    {"name": "embedding table", "parameters": 1000, "quantised": False},
    {"name": "all other weights", "parameters": 9000, "quantised": True},
]
BITS = {"bf16": 16, "nf4": 4}
PINS = {
    "models": {"base": {"repo": "org/model", "revision": "abc123", "template_kwargs": {"enable_thinking": False},
                        "parts": {"evidence": "estimated", "items": PARTS}}},
    "decoding": {"temperature": 0, "top_p": 1, "max_new_tokens": 512},
    "gpu": {"lock": "gpu/requirements.lock", "bits": BITS,
            "quantisation": {"type": "nf4", "double": True, "compute_dtype": "bfloat16"}},
}


class Handle:
    def __init__(self, precision):
        self.precision = precision
        self.footprint_gb = 1.0 if precision == "nf4" else 3.0


class FakeBackend:
    def __init__(self, cuda=True, installed=None):
        self.cuda, self.loaded, self.calls = cuda, None, []
        self.installed = installed if installed is not None else {"torch": "2.14.1", "numpy": "2.4.6"}

    def available(self):
        return self.cuda

    def device(self):
        return {"class": "cuda-gpu", "name": "Fake GPU", "memory_gb": 15.36}

    def versions(self):
        return {"python": "3.13.1", "torch": "2.14.1", "transformers": "5.24.1", "bitsandbytes": "0.51.0"}

    def installed_version(self, name):
        return self.installed.get(name)

    def memory(self):
        used = 0.0 if self.loaded is None else self.loaded.footprint_gb
        return {"allocated_gb": used, "reserved_gb": used * 1.5, "card_used_mib": int(100 + used * 1000)}

    def reset_peak(self):
        self.calls.append("reset_peak")

    def peak_allocated_gb(self):
        return self.memory()["allocated_gb"] * 1.1

    def load(self, repo, revision, precision, quantisation):
        self.calls.append(("load", repo, revision, precision, quantisation))
        self.loaded = Handle(precision)
        return self.loaded

    def generate(self, handle, messages, template_kwargs, decoding):
        self.calls.append(("generate", messages, template_kwargs, decoding))
        return {"text": "the answer", "tokens_in": 55, "tokens_out": 50, "prompt_tail": ["a", "b", "c"]}

    def part_counts(self, handle):
        return {"embedding": 100, "quantised_linear": 800, "other": 10}


class Estimate(unittest.TestCase):
    def test_bf16_is_bits_times_weights(self):
        self.assertAlmostEqual(gpu.estimate_gb(PARTS, "bf16", BITS), 10000 * 16 / 8 / 1e9)

    def test_nf4_keeps_unquantised_parts_at_16_bits(self):
        self.assertAlmostEqual(gpu.estimate_gb(PARTS, "nf4", BITS), (1000 * 16 + 9000 * 4) / 8 / 1e9)

    def test_unknown_precision(self):
        with self.assertRaises(KitError):
            gpu.estimate_gb(PARTS, "fp3", BITS)

    def test_parts_from_pins(self):
        self.assertEqual(gpu.parts_from_pins(PINS, "base"), PARTS)
        with self.assertRaises(KitError):
            gpu.parts_from_pins(PINS, "nope")

    def test_import_needs_no_torch(self):
        self.assertNotIn("torch", sys.modules)


class Lock(unittest.TestCase):
    def test_read_lock_skips_comments(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.lock"
            p.write_text("# c\ntorch==2.14.1\n\nnumpy==2.4.6\n")
            self.assertEqual(gpu.read_lock(p), [("torch", "2.14.1"), ("numpy", "2.4.6")])

    def test_check_without_gpu_is_2(self):
        report = gpu.check(FakeBackend(cuda=False), [("torch", "2.14.1")])
        self.assertEqual(report["code"], 2)

    def test_check_matching_is_0(self):
        report = gpu.check(FakeBackend(), [("torch", "2.14.1")])
        self.assertEqual(report["code"], 0)

    def test_check_difference_is_1_and_named(self):
        report = gpu.check(FakeBackend(), [("torch", "2.0.0"), ("numpy", "2.4.6")])
        self.assertEqual(report["code"], 1)
        self.assertEqual([p["name"] for p in report["packages"] if not p["ok"]], ["torch"])


class Session(unittest.TestCase):
    def test_load_and_record(self):
        b = FakeBackend()
        handle, entry = gpu.load_model(b, PINS, "base", "nf4")
        self.assertEqual(entry["precision"], "nf4")
        self.assertEqual(entry["before"]["allocated_gb"], 0.0)
        self.assertEqual(entry["after"]["allocated_gb"], 1.0)
        self.assertEqual(entry["footprint_gb"], 1.0)
        call = [c for c in b.calls if isinstance(c, tuple) and c[0] == "load"][0]
        self.assertEqual(call[2], "abc123")
        self.assertEqual(call[4]["compute_dtype"], "bfloat16")

    def test_append_creates_then_appends_and_validates(self):
        b = FakeBackend()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report" / "gpu-session.json"
            _, e1 = gpu.load_model(b, PINS, "base", "nf4")
            gpu.append_load(path, b, PINS, "base", "m11", e1)
            _, e2 = gpu.load_model(b, PINS, "base", "bf16")
            gpu.append_load(path, b, PINS, "base", "m11", e2)
            gpu.append_answer(path, b, PINS, "base", "m11", {"precision": "nf4", "bundle_id": "inc-0001", "tokens_in": 1,
                                                          "tokens_out": 2, "seconds": 1.0, "tokens_per_s": 2.0, "text": "x"})
            doc = json.loads(path.read_text())
            self.assertEqual([l["precision"] for l in doc["loads"]], ["nf4", "bf16"])
            self.assertEqual(len(doc["answers"]), 1)
            self.assertEqual(doc["evidence"], "measured")
            self.assertEqual(doc["model"], {"key": "base", "repo": "org/model", "revision": "abc123"})
            self.assertEqual(validate(doc, load_schema("gpu-session/1")), [])

    def test_unreadable_session_is_a_kit_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text("{nope")
            with self.assertRaises(KitError):
                gpu.read_json(p)

    def test_generate_reports_tokens_per_second(self):
        out = gpu.generate(FakeBackend(), Handle("nf4"), [{"role": "user", "content": "q"}], PINS, "base", clock=iter([0.0, 5.0]).__next__)
        self.assertEqual((out["tokens_out"], out["seconds"], out["tokens_per_s"]), (50, 5.0, 10.0))
        self.assertEqual(out["text"], "the answer")


class Compare(unittest.TestCase):
    def session(self, **alloc):
        return {"loads": [{"precision": p, "after": {"allocated_gb": a}} for p, a in alloc.items()]}

    def test_within(self):
        rows, code = gpu.compare({"precision": "nf4", "estimated_gb": 1.30}, self.session(nf4=1.35), PINS, "base")
        self.assertEqual(code, 0)

    def test_outside(self):
        rows, code = gpu.compare({"precision": "nf4", "estimated_gb": 0.86}, self.session(nf4=1.35), PINS, "base")
        self.assertEqual(code, 1)
        self.assertLess(rows[0]["difference_percent"], -15)

    def test_missing_precision_is_a_kit_error(self):
        with self.assertRaises(KitError):
            gpu.compare({"precision": "nf4", "estimated_gb": 1.0}, self.session(bf16=3.4), PINS, "base")

    def test_both_precisions_two_rows(self):
        rows, _ = gpu.compare({"precision": "nf4", "estimated_gb": 1.33}, self.session(nf4=1.35, bf16=3.45), PINS, "base")
        self.assertEqual([r["precision"] for r in rows], ["nf4", "bf16"])



class ParameterCounts(unittest.TestCase):
    """A 4-bit layer stores packed weights, so counting tensor elements undercounts the model."""

    class Packed:
        def get_nb_trainable_parameters(self):
            return 17432576, 1738007552

        def parameters(self):
            raise AssertionError("the library count must be used when the model offers one")

    class Param:
        def __init__(self, n, grad):
            self.n, self.requires_grad = n, grad

        def numel(self):
            return self.n

    class Plain:
        def parameters(self):
            return [ParameterCounts.Param(10, True), ParameterCounts.Param(90, False)]

    def test_library_count_wins(self):
        self.assertEqual(gpu.TorchBackend().parameter_counts(self.Packed()), (17432576, 1738007552))

    def test_plain_model_counts_elements(self):
        self.assertEqual(gpu.TorchBackend().parameter_counts(self.Plain()), (10, 100))


if __name__ == "__main__":
    unittest.main()
