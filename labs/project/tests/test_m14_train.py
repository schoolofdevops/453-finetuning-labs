"""Module 14: `ft train diff`."""
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ftkit import cli  # noqa: E402

LABS = Path(__file__).resolve().parents[2]

CONFIG = {"schema": "train-config/1", "model": "base", "load": "nf4", "records": "data/train.jsonl", "out": "work/run-a",
          "adapter": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
          "epochs": 2, "learning_rate": 0.0002, "batch_size": 1, "grad_accum": 8, "max_seq_len": 4096,
          "gradient_checkpointing": True, "seed": 42}


def ft(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Diff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def cfg(self, name, **changes):
        doc = copy.deepcopy(CONFIG)
        for key, value in changes.items():
            target = doc
            *parents, last = key.split("__")
            for part in parents:
                target = target[part]
            if value is KeyError:
                del target[last]
            else:
                target[last] = value
        path = self.dir / name
        path.write_text(json.dumps(doc))
        return str(path)

    def test_a_changed_nested_key_is_printed_with_its_dotted_name(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b", adapter__r=8)
        code, out, err = ft("train", "diff", a, b)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("adapter.r: 16 -> 8", out.splitlines())
        self.assertEqual(out.strip().splitlines()[-1], "1 setting differs")

    def test_several_keys_and_the_count_line_last(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b", learning_rate=0.0001, epochs=3, adapter__target_modules=["q_proj"])
        _, out, _ = ft("train", "diff", a, b)
        lines = out.strip().splitlines()
        self.assertIn("learning_rate: 0.0002 -> 0.0001", lines)
        self.assertIn("epochs: 2 -> 3", lines)
        self.assertIn('adapter.target_modules: ["q_proj", "v_proj"] -> ["q_proj"]', lines)
        self.assertEqual(lines[-1], "3 settings differ")

    def test_out_is_reported_apart_and_not_counted(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b")
        _, out, _ = ft("train", "diff", a, b)
        self.assertIn("out: work/run-a -> work/run-b", out)
        self.assertEqual(out.strip().splitlines()[-1], "0 settings differ")

    def test_a_key_set_in_one_file_only(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", max_steps=10)
        _, out, _ = ft("train", "diff", a, b)
        self.assertIn("max_steps: (not set) -> 10", out.splitlines())

    def test_expect_passes_when_exactly_those_keys_differ(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b", adapter__r=8, epochs=3)
        code, out, err = ft("train", "diff", a, b, "--expect", "epochs,adapter.r")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.strip().splitlines()[-1], "2 settings differ")

    def test_expect_fails_with_exit_1_and_names_the_extra_key(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b", adapter__r=8, epochs=3)
        code, out, err = ft("train", "diff", a, b, "--expect", "adapter.r")
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        self.assertNotIn("error:", out)
        self.assertIn("epochs", out)
        self.assertEqual(out.strip().splitlines()[-1], "2 settings differ")

    def test_expect_fails_when_an_expected_key_did_not_change(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b", epochs=3)
        code, out, _ = ft("train", "diff", a, b, "--expect", "epochs,adapter.r")
        self.assertEqual(code, 1)
        self.assertIn("adapter.r", out)

    def test_two_configs_with_one_run_folder_are_still_compared(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", epochs=3)
        code, out, _ = ft("train", "diff", a, b, "--expect", "epochs")
        self.assertEqual(code, 0)
        self.assertIn("same run folder", out)

    def test_expect_may_name_out_without_effect(self):
        a, b = self.cfg("a.json"), self.cfg("b.json", out="work/run-b", epochs=3)
        self.assertEqual(ft("train", "diff", a, b, "--expect", "epochs,out")[0], 0)

    def test_an_invalid_config_is_2(self):
        a = self.cfg("a.json")
        bad = self.dir / "bad.json"
        bad.write_text(json.dumps({"schema": "train-config/1", "model": "base"}))
        code, out, err = ft("train", "diff", a, str(bad))
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error: "))
        self.assertIn("bad.json", err)

    def test_a_missing_file_is_2(self):
        code, _, err = ft("train", "diff", self.cfg("a.json"), str(self.dir / "none.json"))
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error: "))

    def test_the_supplied_m13_config_diffs_with_itself(self):
        path = LABS / "m13" / "work" / "train.json"
        if not path.is_file():
            self.skipTest("m13/work/train.json is not here")
        code, out, _ = ft("train", "diff", str(path), str(path))
        self.assertEqual(code, 0)
        self.assertEqual(out.strip().splitlines()[-1], "0 settings differ")


if __name__ == "__main__":
    unittest.main()
