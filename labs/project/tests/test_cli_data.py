"""Tests for `ft data build`: exit codes and output, in process."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ftkit import cli
from ftkit.core.records import sha256_of_lines

LABS = Path(__file__).resolve().parents[2]
SEED = LABS / "shared" / "bundles" / "seed"

BARE_BUILDER = '''
import json
from ftkit.core.bundle import render_items
from ftkit.core.records import prompt_text

def build_record(bundle, kind, prompt_id):
    messages = %s
    return {"schema": "record/1", "record_id": f"{bundle.id}.{kind}", "bundle_id": bundle.id,
            "blueprint_id": bundle.meta["blueprint_id"], "split": bundle.meta["split"], "kind": kind,
            "messages": messages,
            "meta": {"family": bundle.meta["family"], "case_type": bundle.meta["case_type"], "tokens_in": None,
                     "tokens_out": None, "truncated": False, "prompt_id": prompt_id, "redacted": {}}}
'''
THREE_MESSAGES = '''[{"role": "system", "content": prompt_text("k8s-rca", prompt_id)},
                {"role": "user", "content": render_items(bundle.items)},
                {"role": "assistant", "content": json.dumps(bundle.reference["answer"])}]'''


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "work" / "records.jsonl"

    def builder(self, messages=THREE_MESSAGES):
        path = self.dir / "mine.py"
        path.write_text(BARE_BUILDER % messages)
        return str(path)

    def leaky_bundle(self):
        folder = self.dir / "inc-0001"
        shutil.copytree(SEED / "inc-0001", folder)
        logs = folder / "evidence" / "E3-logs.txt"
        logs.write_text(logs.read_text() + "INFO tracking-api sent Authorization: Bearer EXAMPLE-not-a-real-token\n")
        return str(folder)


class Build(Tmp):
    def test_builds_one_bundle_and_says_what_it_wrote(self):
        code, out, err = run("data", "build", "--bundle", "inc-0001", "--out", str(self.out))
        self.assertEqual((code, err), (0, ""))
        lines = self.out.read_text().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["record_id"], "inc-0001.diagnose")
        self.assertIn("built 1 record from 1 bundle (diagnose)", out)
        self.assertIn("redacted: nothing matched", out)
        self.assertIn(f"sha256: {sha256_of_lines(lines)}", out)
        self.assertIn(f"wrote {self.out}", out)

    def test_without_a_bundle_it_builds_every_seed_bundle(self):
        code, out, _ = run("data", "build", "--out", str(self.out))
        self.assertEqual(code, 0)
        self.assertEqual(len(self.out.read_text().splitlines()), 12)
        self.assertIn("built 12 records from 12 bundles (diagnose)", out)

    def test_kinds_are_built_in_the_order_given_for_each_bundle(self):
        code, _, _ = run("data", "build", "--bundle", "inc-0001", "--bundle", "inc-0002", "--kind", "classify", "--kind", "extract", "--out", str(self.out))
        self.assertEqual(code, 0)
        ids = [json.loads(l)["record_id"] for l in self.out.read_text().splitlines()]
        self.assertEqual(ids, ["inc-0001.classify", "inc-0001.extract", "inc-0002.classify", "inc-0002.extract"])

    def test_the_records_pass_ft_check(self):
        run("data", "build", "--out", str(self.out))
        code, out, _ = run("check", str(self.out.parent))
        self.assertEqual(code, 0, out)

    def test_json_prints_one_object_and_nothing_else(self):
        code, out, _ = run("data", "build", "--bundle", "inc-0001", "--out", str(self.out), "--json")
        doc = json.loads(out)
        self.assertEqual((code, doc["records"], doc["bundles"], doc["kinds"], doc["redacted"]), (0, 1, 1, ["diagnose"], {}))

    def test_a_builder_of_your_own_replaces_the_kits(self):
        code, out, _ = run("data", "build", "--bundle", "inc-0001", "--impl", self.builder(), "--out", str(self.out))
        self.assertEqual(code, 0, out)

    def test_the_kits_builder_redacts_and_reports_the_count(self):
        code, out, _ = run("data", "build", "--bundle", self.leaky_bundle(), "--out", str(self.out))
        self.assertEqual(code, 0, out)
        self.assertIn("redacted: 1 value (bearer-token 1)", out)
        self.assertNotIn("EXAMPLE", self.out.read_text())


class Refusals(Tmp):
    def test_a_record_that_fails_a_check_exits_1_and_writes_nothing(self):
        code, out, err = run("data", "build", "--bundle", "inc-0001", "--impl", self.builder("[]"), "--out", str(self.out))
        self.assertEqual(code, 1)
        self.assertIn("invalid: inc-0001.diagnose: messages: must have at least 3 items", out)
        self.assertIn("1 problem in 1 record", out)
        self.assertIn("nothing was written", out)
        self.assertFalse(self.out.exists())

    def test_a_leak_exits_1_names_the_rule_and_never_prints_the_value(self):
        code, out, err = run("data", "build", "--bundle", self.leaky_bundle(), "--impl", self.builder(), "--out", str(self.out))
        self.assertEqual(code, 1)
        self.assertIn("bearer-token", out)
        self.assertNotIn("EXAMPLE", out + err)
        self.assertFalse(self.out.exists())

    def test_an_existing_file_is_left_alone_when_the_build_is_refused(self):
        self.out.parent.mkdir(parents=True)
        self.out.write_text("old\n")
        run("data", "build", "--bundle", "inc-0001", "--impl", self.builder("[]"), "--out", str(self.out))
        self.assertEqual(self.out.read_text(), "old\n")


class SetupProblems(Tmp):
    def assertSetupProblem(self, *args, says=None):
        code, out, err = run("data", "build", "--out", str(self.out), *args)
        self.assertEqual(code, 2, (out, err))
        self.assertTrue(err.startswith("error: "), err)
        if says:
            self.assertIn(says, err)
        self.assertFalse(self.out.exists())

    def test_no_out_is_a_usage_error(self):
        self.assertEqual(run("data", "build", "--bundle", "inc-0001")[0], 2)

    def test_no_subcommand(self):
        code, _, err = run("data")
        self.assertEqual(code, 2)
        self.assertIn("ft data build", err)

    def test_unknown_bundle(self):
        self.assertSetupProblem("--bundle", "inc-4242", says="inc-4242")

    def test_a_bundle_without_a_reference_answer(self):
        folder = self.dir / "inc-0001"
        shutil.copytree(SEED / "inc-0001", folder)
        (folder / "reference" / "answer.json").unlink()
        self.assertSetupProblem("--bundle", str(folder), says="reference/answer.json")

    def test_unknown_kind(self):
        self.assertSetupProblem("--bundle", "inc-0001", "--kind", "poem", says="poem")

    def test_unknown_prompt(self):
        self.assertSetupProblem("--bundle", "inc-0001", "--prompt", "nope-v9", says="nope-v9")

    def test_impl_file_missing(self):
        self.assertSetupProblem("--bundle", "inc-0001", "--impl", str(self.dir / "none.py"), says="none.py")

    def test_impl_without_the_function(self):
        path = self.dir / "empty.py"
        path.write_text("x = 1\n")
        self.assertSetupProblem("--bundle", "inc-0001", "--impl", str(path), says="build_record")

    def test_impl_that_raises(self):
        path = self.dir / "boom.py"
        path.write_text("def build_record(bundle, kind, prompt_id):\n    return bundle.nothing\n")
        self.assertSetupProblem("--bundle", "inc-0001", "--impl", str(path), says="AttributeError")

    def test_impl_that_returns_the_wrong_type(self):
        path = self.dir / "text.py"
        path.write_text("def build_record(bundle, kind, prompt_id):\n    return 'text'\n")
        self.assertSetupProblem("--bundle", "inc-0001", "--impl", str(path), says="dict")


if __name__ == "__main__":
    unittest.main()
