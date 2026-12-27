"""Tests for the k8s-rca task's data rules: what it strips to find duplicates and what each cause leaves in the evidence."""
import json
import re
import unittest
from pathlib import Path

from ftkit.core import dataset
from ftkit.core.bundlecheck import bundle_dirs
from ftkit.core.records import build, load_bundle, task_builder

SEED = Path(__file__).resolve().parents[2] / "shared" / "bundles" / "seed"
TASK = "k8s-rca"


def seed_records():
    builder = task_builder(TASK)
    out = []
    for folder in bundle_dirs(SEED):
        records, problems = build([load_bundle(folder)], ["diagnose"], TASK, builder)
        assert not problems, problems
        out.append(records[0])
    return out


class Normalise(unittest.TestCase):
    rules = dataset.normalise_rules(TASK)

    def strip(self, text):
        return dataset.normalise(text, self.rules)

    def test_the_task_names_its_group_key(self):
        self.assertEqual(dataset.group_key(TASK), "blueprint_id")

    def test_twelve_different_incidents_have_twelve_keys(self):
        keys = {dataset.dedupe_key(r, self.rules) for r in seed_records()}
        self.assertEqual(len(keys), 12)

    def test_every_rule_matches_something_in_the_recorded_evidence(self):
        text = "\n".join(r["messages"][1]["content"] for r in seed_records())
        for rule in self.rules:
            self.assertTrue(re.search(rule["pattern"], text), f"rule {rule['name']} matches nothing in the twelve incidents")

    def test_ages_are_stripped_but_probe_settings_and_the_capture_header_are_not(self):
        self.assertEqual(self.strip("2m37s      Normal    Scheduled"), "<age>      Normal    Scheduled")
        self.assertEqual(self.strip("41s (x5 over 119s)  kubelet"), "<age>  kubelet")
        stable = "[E2] describe pod (captured at +120s)\nReadiness: http-get http://:8080/healthz delay=0s timeout=1s period=5s"
        self.assertEqual(self.strip(stable), stable)

    def test_times_in_every_form_are_stripped(self):
        self.assertEqual(self.strip("2026-12-24T18:55:50.462949028Z 2026-12-24 18:55:50,461 INFO x"), "<time> <time> INFO x")
        self.assertEqual(self.strip("Started:  Fri, 25 Dec 2026 00:25:50 +0530"), "Started:  <time>")

    def test_pod_names_hashes_ips_and_ids_are_stripped(self):
        self.assertEqual(self.strip("pod/tracking-api-6c4bfb8b95-795ds on 10.244.0.7"), "pod/tracking-api-<hash>-<id> on <ip>")
        self.assertEqual(self.strip("replicaset/tracking-api-6c4bfb8b95"), "replicaset/tracking-api-<hash>")
        self.assertEqual(self.strip("pod-template-hash=6c4bfb8b95"), "pod-template-hash=<hash>")
        self.assertEqual(self.strip("kube-api-access-fb6g5"), "kube-api-access-<id>")
        self.assertEqual(self.strip("TokenExpirationSeconds:  3607"), "TokenExpirationSeconds: <n>")
        self.assertEqual(self.strip("(8dc5e389-9561-4365-b53f-f4af71c48651)"), "(<uid>)")
        self.assertEqual(self.strip("containerd://" + "ab12" * 16), "containerd://<id>")

    def test_ordinary_words_and_names_are_left_alone(self):
        for text in ("kube-controller-manager", "ft-seed-control-plane", "python:3.12-alpine", "label-printer-service",
                     "Restart Count:  4", "TRACKING_DB_URL"):
            self.assertEqual(self.strip(text), text)


class Support(unittest.TestCase):
    causes = dataset.support_rules(TASK)

    def test_every_recorded_diagnosis_is_supported_by_the_evidence_it_cites(self):
        for record in seed_records():
            status, problem = dataset.support_problem(record, self.causes)
            self.assertIn(status, ("supported", "skipped"), problem)
        statuses = [dataset.support_problem(r, self.causes)[0] for r in seed_records()]
        self.assertEqual(statuses.count("supported"), 10)

    def test_a_different_cause_on_the_same_evidence_is_not_supported(self):
        record = next(r for r in seed_records() if r["bundle_id"] == "inc-0006")
        answer = json.loads(record["messages"][2]["content"])
        answer["cause_code"] = "resources.memory-limit-too-low"
        record["messages"][2]["content"] = json.dumps(answer)
        status, problem = dataset.support_problem(record, self.causes)
        self.assertEqual(status, "unsupported")
        self.assertIn("OOMKilled", problem)

    def test_each_cause_has_signs_and_they_are_the_task_taxonomys_codes(self):
        taxonomy = json.loads((Path(__file__).resolve().parents[1] / "tasks" / TASK / "taxonomy.json").read_text())
        codes = {m["code"] for f in taxonomy["families"] for m in f["mechanisms"]}
        self.assertTrue({c["cause_code"] for c in self.causes} <= codes)
        self.assertEqual(len(self.causes), 10)


if __name__ == "__main__":
    unittest.main()
