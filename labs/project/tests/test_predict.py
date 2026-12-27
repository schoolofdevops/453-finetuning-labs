"""Tests for ftkit.core.predict: one prediction line, the run manifest, and a run over bundles (module 9)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core import predict as pr
from ftkit.core.schema import load_schema, validate

GOOD = {"schema": "answer/1", "verdict": "healthy", "cause_code": None, "component": None, "evidence_ids": ["E1"],
        "confidence": "low", "unknowns": [], "next_check": "none"}


def make_bundle(root, name):
    folder = Path(root) / name
    (folder / "evidence").mkdir(parents=True)
    (folder / "evidence" / "E1-events.txt").write_text("all quiet\n")
    (folder / "evidence" / "evidence.json").write_text(json.dumps(
        {"schema": "evidence/1", "items": [{"id": "E1", "kind": "events", "path": "E1-events.txt", "captured_s": 5, "lines": 1}]}))
    return folder


def validator(answer, ids):
    return [] if answer.get("verdict") == "healthy" else ["verdict is not healthy"]


class Ticks:
    """A clock that moves 0.5 s at each call."""
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        self.t += 0.5
        return self.t


class PredictOne(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bundle = make_bundle(tmp.name, "inc-0001")
        self.sent = []

    def ask(self, reply):
        def fn(messages):
            self.sent.append(messages)
            return reply
        return fn

    def one(self, reply):
        return pr.predict_one(self.bundle, "SYSTEM TEXT", self.ask(reply), validator, run_id="20261227T000000-aaaa",
                              system="B0", clock=Ticks())

    def test_messages_are_the_prompt_then_the_rendered_evidence(self):
        self.one(json.dumps(GOOD))
        self.assertEqual([m["role"] for m in self.sent[0]], ["system", "user"])
        self.assertEqual(self.sent[0][0]["content"], "SYSTEM TEXT")
        self.assertIn("[E1] events (captured at +5s)\nall quiet", self.sent[0][1]["content"])

    def test_valid_answer_is_kept_and_the_raw_text_unchanged(self):
        raw = json.dumps(GOOD)
        line = self.one(raw)
        self.assertEqual((line["valid"], line["invalid_reason"], line["output"], line["raw"]), (True, None, GOOD, raw))
        self.assertEqual((line["record_id"], line["kind"], line["system"]), ("inc-0001.diagnose", "diagnose", "B0"))
        self.assertEqual(line["latency_ms"], 500)
        self.assertEqual(validate(line, load_schema("prediction/1")), [])

    def test_prose_is_invalid_and_not_repaired(self):
        line = self.one("The pod is fine.")
        self.assertFalse(line["valid"])
        self.assertIsNone(line["output"])
        self.assertIn("JSON", line["invalid_reason"])
        self.assertEqual(line["raw"], "The pod is fine.")

    def test_code_fence_is_invalid_and_not_repaired(self):
        line = self.one("```json\n" + json.dumps(GOOD) + "\n```")
        self.assertFalse(line["valid"])

    def test_json_that_is_not_an_object_is_invalid(self):
        self.assertFalse(self.one("[1, 2]")["valid"])

    def test_contract_problems_are_the_reason(self):
        line = self.one(json.dumps({**GOOD, "verdict": "diagnosed"}))
        self.assertFalse(line["valid"])
        self.assertIn("verdict is not healthy", line["invalid_reason"])
        self.assertIsNone(line["output"])


class Manifest(unittest.TestCase):
    def test_records_hash_depends_on_order_and_ids(self):
        a = pr.records_sha256(["inc-0001.diagnose", "inc-0002.diagnose"])
        self.assertEqual(a, hashlib.sha256(b"inc-0001.diagnose\ninc-0002.diagnose\n").hexdigest())
        self.assertNotEqual(a, pr.records_sha256(["inc-0002.diagnose", "inc-0001.diagnose"]))

    def test_run_id_is_a_utc_timestamp_and_four_hex(self):
        from datetime import datetime, timezone
        run_id = pr.new_run_id(datetime(2026, 12, 27, 9, 8, 7, tzinfo=timezone.utc), "ab12")
        self.assertEqual(run_id, "20261227T090807-ab12")

    def test_manifest_holds_what_must_match_between_two_systems(self):
        m = pr.manifest(run_id="r", module="m9", system="B1", model={"key": "base"}, split="val",
                        record_ids=["inc-0001.diagnose"], prompt={"id": "engineered-v1", "file": "x.md", "sha256": "s"},
                        decoding={"temperature": 0, "top_p": 1, "max_new_tokens": 512, "seed": 453},
                        limits={"max_input_tokens": 7168, "context_tokens": 8192}, template={"sha256": "t"},
                        device={"class": "cpu"}, wall_s=3.2, per_answer_s=1.6)
        self.assertEqual((m["schema"], m["kind"], m["evidence"], m["system"]), ("run/1", "predict", "measured", "B1"))
        self.assertEqual(m["dataset"]["records"], 1)
        self.assertEqual(m["dataset"]["records_sha256"], pr.records_sha256(["inc-0001.diagnose"]))
        self.assertEqual(m["decoding"]["seed"], 453)
        self.assertEqual(m["timing"], {"wall_s": 3.2, "per_answer_s": 1.6, "peak_memory_gb": None})


class RunAll(unittest.TestCase):
    def test_every_bundle_gets_one_line_in_order_and_progress_is_reported(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folders = [make_bundle(tmp.name, n) for n in ("inc-0002", "inc-0001")]
        seen = []
        lines = pr.run_all(folders, "S", lambda m: json.dumps(GOOD), validator, run_id="r", system="B0",
                           clock=Ticks(), progress=lambda i, n, line: seen.append((i, n, line["record_id"])))
        self.assertEqual([l["record_id"] for l in lines], ["inc-0002.diagnose", "inc-0001.diagnose"])
        self.assertEqual(seen, [(1, 2, "inc-0002.diagnose"), (2, 2, "inc-0001.diagnose")])

    def test_no_bundle_is_an_error(self):
        with self.assertRaises(KitError):
            pr.run_all([], "S", lambda m: "", validator, run_id="r", system="B0")


if __name__ == "__main__":
    unittest.main()
