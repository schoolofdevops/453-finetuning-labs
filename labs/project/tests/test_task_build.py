"""Tests for tasks/k8s-rca/build.py, the task's record builder, on the twelve seed bundles."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ftkit.core.records import build, check_record, load_bundle, sha256_of_lines, task_builder, to_line

SEED = Path(__file__).resolve().parents[2] / "shared" / "bundles" / "seed"
TASK = "k8s-rca"
KINDS = ["diagnose", "rca", "classify", "extract"]


def bundles():
    return [load_bundle(p) for p in sorted(SEED.glob("inc-*"))]


class Builder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundles = bundles()
        cls.records, cls.problems = build(cls.bundles, KINDS, TASK, task_builder(TASK))

    def test_every_kind_of_every_seed_bundle_passes_the_checks(self):
        self.assertEqual(self.problems, [])
        self.assertEqual(len(self.records), 12 * 4)

    def test_the_record_has_the_fields_of_contract_5_5(self):
        record = next(r for r in self.records if r["record_id"] == "inc-0001.diagnose")
        self.assertEqual(list(record), ["schema", "record_id", "bundle_id", "blueprint_id", "split", "kind", "messages", "meta"])
        self.assertEqual((record["bundle_id"], record["blueprint_id"], record["split"]), ("inc-0001", "bp-001", "train"))
        self.assertEqual([m["role"] for m in record["messages"]], ["system", "user", "assistant"])
        self.assertEqual(record["meta"], {"family": "config", "case_type": "fault", "tokens_in": None, "tokens_out": None,
                                          "truncated": False, "prompt_id": "contract-v1", "redacted": {}})

    def test_the_diagnose_response_is_the_reference_answer_as_one_string_in_its_own_key_order(self):
        for bundle, record in zip(self.bundles, [r for r in self.records if r["kind"] == "diagnose"]):
            self.assertEqual(record["messages"][2]["content"], json.dumps(bundle.reference["answer"], ensure_ascii=False))

    def test_the_input_never_holds_the_reference_or_the_teaching_text(self):
        for bundle, record in zip(self.bundles, [r for r in self.records if r["kind"] == "diagnose"]):
            teaching = (bundle.path / "teaching" / "explanation.md").read_text(encoding="utf-8").splitlines()[2]
            text = json.dumps(record["messages"][:2])
            self.assertNotIn(json.dumps(teaching)[1:-1], text)
            self.assertNotIn(json.dumps(bundle.reference["answer"]["next_check"])[1:-1], text)

    def test_classify_gives_the_family_or_the_verdict(self):
        labels = {r["bundle_id"]: json.loads(r["messages"][2]["content"])["label"] for r in self.records if r["kind"] == "classify"}
        self.assertEqual(labels["inc-0001"], "config")
        self.assertEqual(labels["inc-0003"], "service-networking")
        self.assertEqual(labels["inc-0002"], "healthy")
        self.assertEqual(labels["inc-0004"], "insufficient-evidence")

    def test_extract_copies_a_line_of_the_evidence(self):
        record = next(r for r in self.records if r["record_id"] == "inc-0001.extract")
        target = json.loads(record["messages"][2]["content"])
        self.assertEqual((target["evidence_id"], target["quote"]), ("E3", "required environment variable TRACKING_DB_URL is not set"))
        self.assertEqual(target["component"], {"kind": "Deployment", "name": "tracking-api", "namespace": "quayside"})
        healthy = json.loads(next(r for r in self.records if r["record_id"] == "inc-0002.extract")["messages"][2]["content"])
        self.assertIsNone(healthy["component"])

    def test_the_report_input_holds_the_reference_diagnosis_and_the_target_is_a_draft_from_the_claims(self):
        record = next(r for r in self.records if r["record_id"] == "inc-0001.rca")
        user = record["messages"][1]["content"]
        self.assertIn("\n\n[diagnosis]\n", user)
        self.assertTrue(user.endswith(json.dumps(self.bundles[0].reference["answer"], ensure_ascii=False)))
        target = json.loads(record["messages"][2]["content"])
        claims = self.bundles[0].reference["claims"]
        self.assertEqual(target["summary"], claims[0]["claim"])
        self.assertEqual(target["impact"], claims[-1]["claim"])
        self.assertEqual(target["root_cause"], "A required environment variable is not set")
        self.assertEqual(target["timeline"][0], {"at": "evidence captured at +120s", "event": claims[0]["claim"], "evidence_ids": ["E3"]})
        self.assertIsNone(json.loads(next(r for r in self.records if r["record_id"] == "inc-0002.rca")["messages"][2]["content"])["root_cause"])

    def test_the_diagnose_record_uses_the_contract_prompt(self):
        record = next(r for r in self.records if r["record_id"] == "inc-0001.diagnose")
        self.assertIn("answer/1", record["messages"][0]["content"])

    def test_the_build_is_deterministic(self):
        again, _ = build(bundles(), KINDS, TASK, task_builder(TASK))
        self.assertEqual(sha256_of_lines([to_line(r) for r in again]), sha256_of_lines([to_line(r) for r in self.records]))


class Secrets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "inc-0001"
        shutil.copytree(SEED / "inc-0001", self.folder)
        logs = self.folder / "evidence" / "E3-logs.txt"
        logs.write_text(logs.read_text() + "2026-12-24T18:55:51Z INFO tracking-api sent Authorization: Bearer EXAMPLE-not-a-real-token\n")
        manifest = self.folder / "evidence" / "E4-manifest.yaml"
        manifest.write_text(manifest.read_text().replace("postgres://tracking@", "postgres://tracking:EXAMPLE-not-a-real-password@"))

    def test_the_kits_builder_redacts_before_it_renders_and_counts_what_it_removed(self):
        bundle = load_bundle(self.folder)
        records, problems = build([bundle], ["diagnose"], TASK, task_builder(TASK))
        self.assertEqual(problems, [])
        text = json.dumps(records[0])
        self.assertNotIn("EXAMPLE", text)
        self.assertIn("[REDACTED:bearer-token]", text)
        self.assertEqual(records[0]["meta"]["redacted"], {"bearer-token": 1, "password-in-url": 1})


if __name__ == "__main__":
    unittest.main()
