"""Tests for ftkit.core.schema, the schema files and `check` against them."""
import copy
import json
import re
import tempfile
import unittest
from pathlib import Path

from ftkit.core import schema
from ftkit.core.check import check_dir


class Validate(unittest.TestCase):
    def test_types(self):
        for value, name in (({}, "object"), ([], "array"), ("a", "string"), (1, "integer"), (1.5, "number"),
                            (1, "number"), (True, "boolean"), (None, "null")):
            self.assertEqual(schema.validate(value, {"type": name}), [], (value, name))
        for value, name in ((True, "integer"), (True, "number"), (1.5, "integer"), ("1", "number"), ([], "object")):
            self.assertEqual(len(schema.validate(value, {"type": name})), 1, (value, name))

    def test_type_list(self):
        self.assertEqual(schema.validate(None, {"type": ["string", "null"]}), [])
        self.assertEqual(schema.validate("a", {"type": ["string", "null"]}), [])
        self.assertEqual(schema.validate(1, {"type": ["string", "null"]}), ["must be a string or null"])

    def test_wrong_type_message_names_the_path(self):
        s = {"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "string"}}}}}
        self.assertEqual(schema.validate({"a": {"b": 3}}, s), ["a.b: must be a string"])
        self.assertEqual(schema.validate([], s), ["must be an object"])

    def test_required_and_additional_properties(self):
        s = {"type": "object", "required": ["key"], "properties": {"key": {}}, "additionalProperties": False}
        self.assertEqual(schema.validate({}, s), ['missing "key"'])
        self.assertEqual(schema.validate({"key": 1, "extra": 2}, s), ['unexpected "extra"'])
        nested = {"type": "object", "properties": {"chosen": s}}
        self.assertEqual(schema.validate({"chosen": {}}, nested), ['chosen: missing "key"'])

    def test_enum_and_const(self):
        self.assertEqual(schema.validate("c", {"enum": ["a", "b"]}), ['must be one of: "a", "b"'])
        self.assertEqual(schema.validate("a", {"enum": ["a", "b"]}), [])
        self.assertEqual(schema.validate("x/2", {"const": "x/1"}), ['must be "x/1"'])
        self.assertEqual(schema.validate("x/1", {"const": "x/1"}), [])

    def test_strings(self):
        self.assertEqual(schema.validate("", {"type": "string", "minLength": 1}), ["must not be empty"])
        self.assertEqual(schema.validate("ab", {"type": "string", "minLength": 3}), ["must be at least 3 characters"])
        self.assertEqual(schema.validate("zz", {"type": "string", "pattern": "^[0-9a-f]{40}$"}),
                         ["must match ^[0-9a-f]{40}$"])
        self.assertEqual(schema.validate("a" * 40, {"type": "string", "pattern": "^[0-9a-f]{40}$"}), [])

    def test_numbers(self):
        s = {"type": "integer", "minimum": 0, "maximum": 4}
        self.assertEqual(schema.validate(-1, s), ["must be at least 0"])
        self.assertEqual(schema.validate(5, s), ["must be at most 4"])
        self.assertEqual(schema.validate(4, s), [])

    def test_arrays(self):
        s = {"type": "array", "minItems": 2, "maxItems": 3, "items": {"type": "string", "minLength": 1}}
        self.assertEqual(schema.validate(["a"], s), ["must have at least 2 items"])
        self.assertEqual(schema.validate(["a"] * 4, s), ["must have at most 3 items"])
        self.assertEqual(schema.validate([], {"minItems": 1}), ["must have at least 1 item"])
        self.assertEqual(schema.validate({"r": ["a", ""]}, {"properties": {"r": s}}), ["r[1]: must not be empty"])

    def test_type_error_stops_further_checks_on_that_value(self):
        self.assertEqual(schema.validate("x", {"type": "object", "required": ["a"]}), ["must be an object"])

    def test_every_problem_is_listed(self):
        s = {"type": "object", "required": ["a", "b"]}
        self.assertEqual(schema.validate({}, s), ['missing "a"', 'missing "b"'])


class SchemaFiles(unittest.TestCase):
    def test_find_by_name(self):
        path = schema.schema_path("conversation/1")
        self.assertEqual(path.name, "conversation-1.schema.json")
        self.assertTrue(path.is_file())
        self.assertIsNone(schema.schema_path("nothing-here/1"))
        self.assertIsNone(schema.schema_path("../evil/1"))
        self.assertIsNone(schema.schema_path(7))

    def test_all_three_files_are_valid_json_objects(self):
        for name in ("conversation/1", "bakeoff/1", "base-decision/1"):
            self.assertIsInstance(schema.load_schema(name), dict, name)

    def test_conversation(self):
        good = {"schema": "conversation/1", "id": "c1", "messages": [{"role": "user", "content": "hi"}]}
        s = schema.load_schema("conversation/1")
        self.assertEqual(schema.validate(good, s), [])
        bad = {"schema": "conversation/1", "id": "", "messages": [{"role": "bot", "content": ""}]}
        self.assertEqual(schema.validate(bad, s), ["id: must not be empty",
                                                  'messages[0].role: must be one of: "system", "user", "assistant"',
                                                  "messages[0].content: must not be empty"])
        self.assertEqual(schema.validate({"schema": "conversation/1", "id": "c", "messages": []}, s),
                         ["messages: must have at least 1 item"])

    def test_bakeoff(self):
        good = {"schema": "bakeoff/1", "model_key": "base-alt", "prompt_id": "p1", "seconds": 1.5, "text": ""}
        s = schema.load_schema("bakeoff/1")
        self.assertEqual(schema.validate(good, s), [])
        bad = dict(good, model_key="gpt", seconds=-1)
        del bad["text"]
        self.assertEqual(schema.validate(bad, s), ['missing "text"', 'model_key: must be one of: "base", "base-small", "base-alt"',
                                                  "seconds: must be at least 0"])

    def test_base_decision(self):
        s = schema.load_schema("base-decision/1")
        cand = {"key": "base", "licence": "Apache-2.0", "parameters": "2.0 billion", "context_length": "32768",
                "intended_use": "chat", "template_marker": "<|im_start|>", "acceptable_answers": 3, "seconds_total": 40.5}
        good = {"schema": "base-decision/1",
                "candidates": [dict(cand, key=k) for k in ("base", "base-small", "base-alt")],
                "constraints": {"hardware": "laptop", "latency": "10 s", "privacy": "local", "licence": "permissive"},
                "chosen": {"key": "base", "revision": "a" * 40, "reasons": ["fits"]}}
        self.assertEqual(schema.validate(good, s), [])
        bad = copy.deepcopy(good)
        bad["candidates"][1]["licence"] = ""
        bad["candidates"][2]["acceptable_answers"] = 9
        bad["constraints"]["hardware"] = ""
        bad["chosen"] = {"revision": "main", "reasons": []}
        self.assertEqual(schema.validate(bad, s), [
            "candidates[1].licence: must not be empty",
            "candidates[2].acceptable_answers: must be at most 4",
            "constraints.hardware: must not be empty",
            'chosen: missing "key"',
            "chosen.revision: must match ^[0-9a-f]{40}$",
            "chosen.reasons: must have at least 1 item"])
        short = copy.deepcopy(good)
        short["candidates"].pop()
        self.assertEqual(schema.validate(short, s), ["candidates: must have at least 3 items"])

    def test_pyproject_ships_the_schema_files(self):
        text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
        self.assertIn("ftkit.schemas", text)
        self.assertIn("*.schema.json", text)


class CheckAgainstSchemas(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_problems_carry_path_and_line(self):
        (self.dir / "c.json").write_text(json.dumps({"schema": "conversation/1", "id": "", "messages": [{"role": "user", "content": "x"}]}))
        line = json.dumps({"schema": "bakeoff/1", "model_key": "base", "prompt_id": "p", "seconds": 1, "text": "t"})
        bad = json.dumps({"schema": "bakeoff/1", "model_key": "zzz", "prompt_id": "p", "seconds": 1, "text": "t"})
        (self.dir / "b.jsonl").write_text(f"{line}\n\n{bad}\n")
        count, problems = check_dir(self.dir)
        self.assertEqual(count, 2)
        self.assertEqual(len(problems), 2)
        self.assertEqual(problems[0], f'{self.dir / "b.jsonl"} [line 3]: model_key: must be one of: "base", "base-small", "base-alt"')
        self.assertEqual(problems[1], f'{self.dir / "c.json"}: id: must not be empty')

    def test_unknown_schema_name_passes_as_before(self):
        (self.dir / "a.json").write_text('{"schema": "run/1", "anything": 1}')
        self.assertEqual(check_dir(self.dir), (1, []))

    def test_non_string_schema_name_does_not_crash(self):
        (self.dir / "a.json").write_text('{"schema": 5}')
        self.assertEqual(check_dir(self.dir), (1, []))

    def test_missing_schema_field_still_reported(self):
        (self.dir / "a.json").write_text("{}")
        self.assertIn('"schema"', check_dir(self.dir)[1][0])

    def test_broken_json_still_reported_with_line(self):
        (self.dir / "b.jsonl").write_text('{"schema": "p/1"}\n{oops\n')
        self.assertIn("line 2", check_dir(self.dir)[1][0])


if __name__ == "__main__":
    unittest.main()
