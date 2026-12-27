"""Tests for `ft gpu` (module 11). A fake backend stands in for the GPU; no PyTorch is needed."""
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
from test_gpu import FakeBackend  # noqa: E402

from ftkit import cli  # noqa: E402
from ftkit.core import gpu  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402

LABS = Path(__file__).resolve().parents[2]
STARTER = '''def estimate_gb(parts, precision):
    bits = {"bf16": 16, "nf4": 4}[precision]
    return sum(p["parameters"] * bits / 8 for p in parts) / 1e9
'''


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
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.old)


class Estimate(InTmp):
    def test_parts_table(self):
        code, out, _ = run("gpu", "estimate", "--model", "base", "--parts")
        self.assertEqual(code, 0)
        self.assertIn("embedding table", out)
        self.assertIn("total", out)

    def test_precision_prints_gb_kit_reference(self):
        code, out, _ = run("gpu", "estimate", "--model", "base", "--precision", "bf16")
        self.assertEqual(code, 0)
        self.assertIn("3.44", out)

    def test_impl_used_and_out_written(self):
        Path("memory.py").write_text(STARTER)
        code, out, _ = run("gpu", "estimate", "--model", "base", "--precision", "nf4", "--impl", "memory.py", "--out", "e.json")
        self.assertEqual(code, 0)
        doc = json.loads(Path("e.json").read_text())
        self.assertEqual(doc["schema"], "gpu-estimate/1")
        self.assertAlmostEqual(doc["estimated_gb"], 0.8603, places=3)
        self.assertEqual(doc["impl"], "memory.py")
        self.assertEqual(validate(doc, load_schema("gpu-estimate/1")), [])

    def test_json_flag(self):
        code, out, _ = run("gpu", "estimate", "--model", "base", "--precision", "nf4", "--json")
        self.assertEqual(json.loads(out)["precision"], "nf4")

    def test_unknown_model_and_missing_impl_are_2(self):
        self.assertEqual(run("gpu", "estimate", "--model", "zzz", "--parts")[0], 2)
        self.assertEqual(run("gpu", "estimate", "--model", "base", "--precision", "nf4", "--impl", "nope.py")[0], 2)

    def test_measured_without_gpu_is_2(self):
        code, _, err = run("gpu", "estimate", "--model", "base", "--measured", backend=FakeBackend(cuda=False))
        self.assertEqual(code, 2)
        self.assertIn("GPU", err)

    def test_measured_with_backend(self):
        code, out, _ = run("gpu", "estimate", "--model", "base", "--measured", backend=FakeBackend())
        self.assertEqual(code, 0)
        self.assertIn("800", out)

    def test_runs_without_torch(self):
        self.assertNotIn("torch", sys.modules)


class Check(InTmp):
    def test_no_gpu_exit_2_points_to_supplied_file(self):
        code, out, err = run("gpu", "check", backend=FakeBackend(cuda=False))
        self.assertEqual(code, 2)
        self.assertIn("m11/supplied/gpu-session.json", out + err)

    def test_gpu_with_other_versions_is_1(self):
        code, out, _ = run("gpu", "check", backend=FakeBackend(installed={"torch": "1.0"}))
        self.assertEqual(code, 1)
        self.assertIn("torch", out)

    def test_json(self):
        code, out, _ = run("gpu", "check", "--json", backend=FakeBackend(cuda=False))
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["code"], 2)


class LoadAsk(InTmp):
    def test_load_appends_entries(self):
        b = FakeBackend()
        self.assertEqual(run("gpu", "load", "--model", "base", "--precision", "nf4", "--module", "m11", backend=b)[0], 0)
        self.assertEqual(run("gpu", "load", "--model", "base", "--precision", "bf16", "--module", "m11", backend=b)[0], 0)
        doc = json.loads(Path("m11/work/report/gpu-session.json").read_text())
        self.assertEqual([l["precision"] for l in doc["loads"]], ["nf4", "bf16"])
        self.assertEqual(validate(doc, load_schema("gpu-session/1")), [])

    def test_load_without_gpu_is_2(self):
        self.assertEqual(run("gpu", "load", "--model", "base", "--precision", "nf4", "--module", "m11", backend=FakeBackend(cuda=False))[0], 2)

    def test_ask_records_answer_without_prompt_text(self):
        # the tmp folder holds no bundles, so point the labs root at the real one through cwd-independent paths
        b = FakeBackend()
        code, out, _ = run("gpu", "ask", "--bundle", "inc-0001", "--precision", "nf4", "--module", "m11", backend=b)
        self.assertEqual(code, 0)
        self.assertIn("the answer", out)
        self.assertIn("tokens", out)
        doc = json.loads(Path("m11/work/report/gpu-session.json").read_text())
        self.assertEqual(doc["answers"][0]["text"], "the answer")
        self.assertEqual(doc["answers"][0]["bundle_id"], "inc-0001")
        self.assertNotIn("prompt", json.dumps(doc["answers"][0]))
        gen = [c for c in b.calls if isinstance(c, tuple) and c[0] == "generate"][0]
        self.assertEqual(gen[1][0]["role"], "system")
        self.assertEqual(gen[2], {"enable_thinking": False})
        self.assertEqual(validate(doc, load_schema("gpu-session/1")), [])

    def test_ask_unknown_bundle_is_2(self):
        self.assertEqual(run("gpu", "ask", "--bundle", "inc-nope", "--precision", "nf4", "--module", "m11", backend=FakeBackend())[0], 2)


class Compare(InTmp):
    def write(self, est, nf4=1.35, bf16=None):
        Path("e.json").write_text(json.dumps({"schema": "gpu-estimate/1", "model": "base", "precision": "nf4", "estimated_gb": est, "impl": None}))
        loads = [{"precision": "nf4", "after": {"allocated_gb": nf4}}]
        if bf16:
            loads.append({"precision": "bf16", "after": {"allocated_gb": bf16}})
        Path("s.json").write_text(json.dumps({"loads": loads}))

    def test_three_outcomes(self):
        self.write(1.33)
        self.assertEqual(run("gpu", "compare", "--estimate", "e.json", "--session", "s.json")[0], 0)
        self.write(0.86)
        code, out, _ = run("gpu", "compare", "--estimate", "e.json", "--session", "s.json")
        self.assertEqual(code, 1)
        self.assertIn("-36", out)
        Path("s.json").write_text("{bad")
        self.assertEqual(run("gpu", "compare", "--estimate", "e.json", "--session", "s.json")[0], 2)
        self.assertEqual(run("gpu", "compare", "--estimate", "e.json", "--session", "missing.json")[0], 2)

    def test_both_rows_and_json(self):
        self.write(1.33, bf16=3.45)
        code, out, _ = run("gpu", "compare", "--estimate", "e.json", "--session", "s.json", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
