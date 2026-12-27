"""Tests for ftkit.core.contract and the `ft contract` commands."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ftkit import cli
from ftkit.core import KitError, contract, schema as schema_mod

LABS = Path(__file__).resolve().parents[2]
SEED = LABS / "shared" / "bundles" / "seed"
IDS = {"E1", "E2", "E3", "E4"}


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def good():
    return {
        "schema": "answer/1", "verdict": "diagnosed", "cause_code": "config.missing-env-var",
        "component": {"kind": "Deployment", "name": "tracking-api", "namespace": "quayside"},
        "evidence_ids": ["E3", "E4"], "confidence": "high", "unknowns": [], "next_check": "Read the Deployment.",
    }


def none_answer(verdict, **extra):
    answer = good() | {"verdict": verdict, "cause_code": None, "component": None, "unknowns": ["the logs are missing"]}
    return answer | extra


class EnumAndSchema(unittest.TestCase):
    def test_empty_enum_allows_nothing_and_says_so(self):
        problems = schema_mod.validate("diagnosed", {"enum": []})
        self.assertEqual(len(problems), 1)
        self.assertIn("empty", problems[0])

    def test_enum_may_contain_null(self):
        self.assertEqual(schema_mod.validate(None, {"type": ["string", "null"], "enum": ["a", None]}), [])

    def test_object_or_null_checks_properties_only_for_objects(self):
        sub = {"type": ["object", "null"], "additionalProperties": False, "required": ["a"], "properties": {"a": {"type": "string"}}}
        self.assertEqual(schema_mod.validate(None, sub), [])
        self.assertEqual(schema_mod.validate({"a": "x"}, sub), [])
        self.assertEqual(len(schema_mod.validate({"b": 1}, sub)), 2)


class TaskFiles(unittest.TestCase):
    def test_taxonomy_has_ten_codes_in_nine_families(self):
        families = contract.load_taxonomy("k8s-rca")["families"]
        self.assertEqual(len(families), 9)
        self.assertEqual(len(contract.cause_codes(families)), 10)

    def test_schema_enum_matches_taxonomy(self):
        schema = contract.load_schema("k8s-rca")
        codes = contract.cause_codes(contract.load_taxonomy("k8s-rca")["families"])
        self.assertEqual(sorted(c for c in schema["properties"]["cause_code"]["enum"] if c), sorted(codes))

    def test_unknown_task_is_a_kit_error(self):
        with self.assertRaises(KitError):
            contract.load_schema("no-such-task")

    def test_prompt_is_short_and_lists_every_code(self):
        text = (contract.task_dir("k8s-rca") / "prompts" / "contract-v1.md").read_text(encoding="utf-8")
        self.assertLess(len(text.split()), 350)
        for code in contract.cause_codes(contract.load_taxonomy("k8s-rca")["families"]):
            self.assertIn(code, text)


class ValidateAnswer(unittest.TestCase):
    def setUp(self):
        self.schema = contract.load_schema("k8s-rca")
        self.rules = contract.load_rules("k8s-rca")

    def check(self, answer, ids=IDS):
        return contract.validate_answer(answer, ids, schema=self.schema, rules=self.rules)

    def test_good_answer(self):
        self.assertEqual(self.check(good()), [])

    def test_reference_answers_of_the_seed_incidents_are_valid(self):
        for n in range(1, 10):
            folder = SEED / f"inc-{n:04d}"
            ref = json.loads((folder / "reference" / "answer.json").read_text(encoding="utf-8"))
            ids = contract.bundle_evidence_ids(folder)
            self.assertEqual(self.check(ref["answer"], ids), [], folder.name)

    def test_not_an_object(self):
        problems = self.check(["x"])
        self.assertEqual(len(problems), 1)
        self.assertIn("answer", problems[0])

    def test_symptom_is_not_a_cause_code(self):
        problems = self.check(good() | {"cause_code": "CrashLoopBackOff"})
        self.assertTrue(any(p.startswith("cause_code") for p in problems), problems)

    def test_missing_evidence_names_the_id_and_the_ids_it_has(self):
        problems = self.check(good() | {"evidence_ids": ["E3", "E9"]})
        self.assertEqual(problems, ["evidence_ids: E9 is not in this bundle (it has E1, E2, E3, E4)"])

    def test_diagnosed_needs_cause_and_component(self):
        problems = self.check(good() | {"cause_code": None, "component": None})
        self.assertEqual(len(problems), 2)
        self.assertTrue(problems[0].startswith("cause_code") and problems[1].startswith("component"), problems)

    def test_healthy_must_have_null_fields(self):
        problems = self.check(good() | {"verdict": "healthy"})
        self.assertEqual([p.split(":")[0] for p in problems], ["cause_code", "component"])

    def test_insufficient_needs_unknowns(self):
        problems = self.check(none_answer("insufficient-evidence", unknowns=[]))
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("unknowns"), problems)

    def test_healthy_and_insufficient_valid(self):
        self.assertEqual(self.check(none_answer("healthy", unknowns=[])), [])
        self.assertEqual(self.check(none_answer("insufficient-evidence")), [])

    def test_schema_problems_come_back_and_cross_rules_are_skipped_for_unknown_verdict(self):
        problems = self.check(good() | {"verdict": "broken", "cause_code": None})
        self.assertTrue(any(p.startswith("verdict") for p in problems))

    def test_every_problem_starts_with_a_field_name(self):
        for p in self.check({"schema": "answer/1"}):
            self.assertRegex(p, r"^[a-z_]+")


class ContractCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, value):
        path = Path(self.tmp.name) / name
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return str(path)

    def test_taxonomy(self):
        code, out, _ = run("contract", "taxonomy")
        self.assertEqual(code, 0)
        lines = out.rstrip("\n").split("\n")
        self.assertEqual(lines[0], "Configuration")
        self.assertIn("  config.missing-env-var", lines[1])
        self.assertIn("A required environment variable is not set", lines[1])
        self.assertEqual(lines[-1], "10 cause codes in 9 families")

    def test_validate_good(self):
        path = self.write("a.json", good())
        code, out, _ = run("contract", "validate", path, "--bundle", "inc-0001")
        self.assertEqual((code, out), (0, f"valid: {path} (bundle inc-0001)\n"))

    def test_validate_reference_object_uses_its_answer(self):
        ref = SEED / "inc-0002" / "reference" / "answer.json"
        self.assertEqual(run("contract", "validate", str(ref), "--bundle", "inc-0002")[0], 0)

    def test_validate_invalid_exit_1(self):
        path = self.write("a.json", good() | {"evidence_ids": ["E9"], "cause_code": "CrashLoopBackOff"})
        code, out, _ = run("contract", "validate", path, "--bundle", "inc-0001")
        self.assertEqual(code, 1)
        lines = out.rstrip("\n").split("\n")
        self.assertTrue(all(l.startswith("invalid: ") for l in lines[:-1]))
        self.assertEqual(lines[-1], "2 problems")
        self.assertIn("E9 is not in this bundle", out)

    def test_one_problem_is_singular(self):
        path = self.write("a.json", good() | {"evidence_ids": ["E9"]})
        self.assertTrue(run("contract", "validate", path, "--bundle", "inc-0001")[1].endswith("1 problem\n"))

    def test_exit_2_cases(self):
        good_path = self.write("a.json", good())
        self.assertEqual(run("contract", "validate", good_path, "--bundle", "inc-9999")[0], 2)
        self.assertEqual(run("contract", "validate", str(Path(self.tmp.name) / "none.json"), "--bundle", "inc-0001")[0], 2)
        self.assertEqual(run("contract", "validate", self.write("b.json", "not json"), "--bundle", "inc-0001")[0], 2)
        self.assertEqual(run("contract", "validate", good_path)[0], 2)
        self.assertEqual(run("contract")[0], 2)

    def test_impl_and_schema(self):
        impl = self.write("v.py", "SCHEMA_PATH = None\n"
                          "def validate_answer(answer, evidence_ids):\n"
                          "    return [] if SCHEMA_PATH and str(SCHEMA_PATH).endswith('x.json') else ['verdict: schema was ' + str(SCHEMA_PATH)]\n")
        path = self.write("a.json", good())
        self.assertEqual(run("contract", "validate", path, "--bundle", "inc-0001", "--impl", impl)[0], 1)
        schema_file = self.write("x.json", "{}")
        self.assertEqual(run("contract", "validate", path, "--bundle", "inc-0001", "--impl", impl, "--schema", schema_file)[0], 0)

    def test_impl_that_raises_or_is_missing_exit_2(self):
        path = self.write("a.json", good())
        stub = self.write("s.py", "def validate_answer(a, e):\n    raise NotImplementedError('write it')\n")
        code, _, err = run("contract", "validate", path, "--bundle", "inc-0001", "--impl", stub)
        self.assertEqual(code, 2)
        self.assertIn("write it", err)
        self.assertEqual(run("contract", "validate", path, "--bundle", "inc-0001", "--impl", str(Path(self.tmp.name) / "no.py"))[0], 2)
        nofn = self.write("n.py", "x = 1\n")
        self.assertEqual(run("contract", "validate", path, "--bundle", "inc-0001", "--impl", nofn)[0], 2)

    def test_schema_flag_without_impl_uses_that_schema(self):
        path = self.write("a.json", good())
        empty = self.write("e.json", json.dumps({"type": "object", "properties": {"verdict": {"enum": []}}}))
        self.assertEqual(run("contract", "validate", path, "--bundle", "inc-0001", "--schema", empty)[0], 1)


if __name__ == "__main__":
    unittest.main()
