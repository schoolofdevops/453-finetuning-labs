"""Tests for ftkit.core.records: loading a bundle, redaction, and the checks a record must pass before it is stored."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core.bundle import render_items
from ftkit.core.records import Bundle, check_record, load_bundle, prompt_text, redact, redaction_rules, scan

SEED = Path(__file__).resolve().parents[2] / "shared" / "bundles" / "seed"
TASK = "k8s-rca"
SENTINEL = "SENTINEL-TEACHING-TEXT"


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)


class LoadBundle(Tmp):
    def make(self, reference=True):
        root = self.dir / "inc-0100"
        (root / "evidence").mkdir(parents=True)
        (root / "reference").mkdir()
        (root / "teaching").mkdir()
        (root / "bundle.json").write_text(json.dumps({"schema": "bundle/1", "bundle_id": "inc-0100", "split": "train"}))
        (root / "evidence" / "E2.txt").write_text("two\n")
        (root / "evidence" / "E1.txt").write_text("one\n")
        (root / "evidence" / "evidence.json").write_text(json.dumps({"schema": "evidence/1", "items": [
            {"id": "E2", "kind": "logs", "path": "E2.txt", "captured_s": 9, "lines": 1},
            {"id": "E1", "kind": "events", "path": "E1.txt", "captured_s": 9, "lines": 1}]}))
        (root / "teaching" / "explanation.md").write_text(SENTINEL)
        if reference:
            (root / "reference" / "answer.json").write_text(json.dumps({"schema": "reference/1", "answer": {"verdict": "healthy"}}))
        return root

    def test_holds_the_id_the_meta_the_items_in_order_and_the_reference(self):
        bundle = load_bundle(self.make())
        self.assertIsInstance(bundle, Bundle)
        self.assertEqual(bundle.id, "inc-0100")
        self.assertEqual(bundle.meta["split"], "train")
        self.assertEqual([i["id"] for i in bundle.items], ["E1", "E2"])
        self.assertEqual(bundle.items[0]["text"], "one\n")
        self.assertEqual(bundle.reference["answer"]["verdict"], "healthy")

    def test_never_reads_the_teaching_folder(self):
        bundle = load_bundle(self.make())
        self.assertNotIn(SENTINEL, repr(bundle))

    def test_a_bundle_without_a_reference_answer_is_a_setup_problem(self):
        with self.assertRaises(KitError) as ctx:
            load_bundle(self.make(reference=False))
        self.assertIn("reference/answer.json", str(ctx.exception))

    def test_a_folder_that_is_not_a_bundle_is_a_setup_problem(self):
        with self.assertRaises(KitError):
            load_bundle(self.dir)


class Redact(unittest.TestCase):
    def setUp(self):
        self.rules = redaction_rules(TASK)

    def test_the_task_has_rules_with_a_kind_and_a_description(self):
        self.assertGreaterEqual(len(self.rules), 4)
        for rule in self.rules:
            self.assertTrue(rule["kind"] and rule["description"] and rule["pattern"])

    def test_a_password_in_an_address_is_replaced_and_the_rest_is_kept(self):
        text, found = redact("url postgres://app:EXAMPLE-pw@db.local:5432/x ok", self.rules)
        self.assertEqual(text, "url postgres://app:[REDACTED:password-in-url]@db.local:5432/x ok")
        self.assertEqual(found, ["password-in-url"])

    def test_an_address_with_a_user_and_no_password_is_left_alone(self):
        text = "postgres://tracking@parcel-db.quayside.svc:5432/parcels"
        self.assertEqual(redact(text, self.rules), (text, []))

    def test_a_bearer_token(self):
        text, found = redact("Authorization: Bearer EXAMPLE-token-0000", self.rules)
        self.assertEqual(text, "Authorization: Bearer [REDACTED:bearer-token]")
        self.assertEqual(found, ["bearer-token"])

    def test_a_value_assigned_to_a_name_that_ends_in_token_secret_password_or_key(self):
        for name in ("API_TOKEN", "db_password", "client-secret", "apiKey", "API_KEY"):
            text, found = redact(f"{name}:  EXAMPLE-value", self.rules)
            self.assertEqual(text, f"{name}:  [REDACTED:secret-assignment]", name)
            self.assertEqual(found, ["secret-assignment"], name)
        text, found = redact("password=EXAMPLE-value&x=1", self.rules)
        self.assertEqual((text, found), ("password=[REDACTED:secret-assignment]&x=1", ["secret-assignment"]))

    def test_an_environment_variable_with_the_value_on_the_next_line(self):
        text, found = redact("- name: TRACKING_API_TOKEN\n  value: EXAMPLE-value\n- name: PORT\n  value: \"8080\"", self.rules)
        self.assertEqual(text, "- name: TRACKING_API_TOKEN\n  value: [REDACTED:secret-env-value]\n- name: PORT\n  value: \"8080\"")
        self.assertEqual(found, ["secret-env-value"])

    def test_kubernetes_words_that_look_like_secrets_are_left_alone(self):
        text = ("TokenExpirationSeconds:  3607\n/var/run/secrets/kubernetes.io/serviceaccount from kube-api-access-fb6g5 (ro)\n"
                "Service Account:  default")
        self.assertEqual(redact(text, self.rules), (text, []))

    def test_redacting_twice_changes_nothing_more(self):
        once, _ = redact("TOKEN: EXAMPLE-value and Bearer EXAMPLE-token-0000", self.rules)
        self.assertEqual(redact(once, self.rules), (once, []))

    def test_every_value_is_counted_each_time(self):
        _, found = redact("a Bearer EXAMPLE-token-0001 b Bearer EXAMPLE-token-0002", self.rules)
        self.assertEqual(found, ["bearer-token", "bearer-token"])

    def test_no_seed_evidence_is_changed(self):
        for path in sorted(SEED.glob("inc-*/evidence/*")):
            text = path.read_text(encoding="utf-8")
            self.assertEqual(redact(text, self.rules), (text, []), str(path))


class Scan(unittest.TestCase):
    def setUp(self):
        self.rules = redaction_rules(TASK)

    def test_counts_what_the_rules_find_by_kind(self):
        found = scan("Bearer EXAMPLE-token-0001 and Bearer EXAMPLE-token-0002 and TOKEN: EXAMPLE-x", self.rules)
        self.assertEqual(found, {"bearer-token": 2, "secret-assignment": 1})

    def test_a_marker_is_not_a_secret(self):
        self.assertEqual(scan("TOKEN: [REDACTED:secret-assignment] Bearer [REDACTED:bearer-token]", self.rules), {})


def record_for(bundle, kind="diagnose", user=None, content=None):
    answer = bundle.reference["answer"]
    return {"schema": "record/1", "record_id": f"{bundle.id}.{kind}", "bundle_id": bundle.id,
            "blueprint_id": bundle.meta["blueprint_id"], "split": bundle.meta["split"], "kind": kind,
            "messages": [{"role": "system", "content": prompt_text(TASK, "contract-v1")},
                         {"role": "user", "content": user if user is not None else render_items(bundle.items)},
                         {"role": "assistant", "content": content if content is not None else json.dumps(answer)}],
            "meta": {"family": bundle.meta["family"], "case_type": bundle.meta["case_type"], "tokens_in": None,
                     "tokens_out": None, "truncated": False, "prompt_id": "contract-v1", "redacted": {}}}


class CheckRecord(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(SEED / "inc-0001")
        self.record = record_for(self.bundle)

    def test_a_good_record_has_no_problems(self):
        self.assertEqual(check_record(self.record, self.bundle, TASK), [])

    def test_a_record_with_no_messages_names_the_field(self):
        self.record["messages"] = []
        problems = check_record(self.record, self.bundle, TASK)
        self.assertEqual(problems, ["inc-0001.diagnose: messages: must have at least 3 items"])

    def test_the_roles_must_be_system_user_assistant(self):
        self.record["messages"][0]["role"] = "user"
        problems = check_record(self.record, self.bundle, TASK)
        self.assertTrue(any("system, user, assistant" in p for p in problems), problems)

    def test_the_response_must_be_json(self):
        problems = check_record(record_for(self.bundle, content="The cause is a missing variable."), self.bundle, TASK)
        self.assertTrue(any("assistant" in p and "not valid JSON" in p for p in problems), problems)

    def test_the_response_must_pass_the_contract(self):
        answer = copy.deepcopy(self.bundle.reference["answer"])
        answer["cause_code"] = "made.up-code"
        problems = check_record(record_for(self.bundle, content=json.dumps(answer)), self.bundle, TASK)
        self.assertTrue(any("cause_code" in p for p in problems), problems)

    def test_an_id_the_bundle_does_not_have_is_named(self):
        answer = copy.deepcopy(self.bundle.reference["answer"])
        answer["evidence_ids"] = ["E3", "E9"]
        problems = check_record(record_for(self.bundle, content=json.dumps(answer)), self.bundle, TASK)
        self.assertTrue(any("E9" in p for p in problems), problems)

    def test_an_id_that_is_in_the_bundle_but_not_in_the_input_is_named(self):
        kept = [i for i in self.bundle.items if i["kind"] in ("events", "logs")]
        problems = check_record(record_for(self.bundle, user=render_items(kept)), self.bundle, TASK)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("E4", problems[0])
        self.assertIn("not in the input", problems[0])
        self.assertIn("E1, E3", problems[0])

    def test_a_quotation_must_be_in_the_item_it_names(self):
        extract = {"schema": "extract/1", "component": None, "evidence_id": "E3", "quote": "no such text"}
        problems = check_record(record_for(self.bundle, kind="extract", content=json.dumps(extract)), self.bundle, TASK)
        self.assertTrue(any("quote" in p and "E3" in p for p in problems), problems)
        extract["quote"] = "required environment variable TRACKING_DB_URL is not set"
        self.assertEqual(check_record(record_for(self.bundle, kind="extract", content=json.dumps(extract)), self.bundle, TASK), [])

    def test_a_secret_looking_value_in_the_input_is_a_leak_and_is_never_printed(self):
        leaky = render_items(self.bundle.items) + "\nAuthorization: Bearer EXAMPLE-token-0000"
        problems = check_record(record_for(self.bundle, user=leaky), self.bundle, TASK)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("bearer-token", problems[0])
        self.assertIn("user", problems[0])
        self.assertNotIn("EXAMPLE-token-0000", problems[0])

    def test_an_unknown_kind_is_a_problem(self):
        record = record_for(self.bundle)
        record["kind"] = "poem"
        problems = check_record(record, self.bundle, TASK)
        self.assertTrue(problems)


if __name__ == "__main__":
    unittest.main()
