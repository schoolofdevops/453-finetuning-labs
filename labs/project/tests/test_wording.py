"""Tests for ftkit.core.wording (what a reworded answer may change) and the length measures in ftkit.core.dataset."""
import unittest

from ftkit.core import dataset, wording

EVIDENCE = "[E1] events (captured at +120s)\nBack-off restarting failed container tracking-api\n\n[E3] logs (captured at +120s)\nrequired environment variable TRACKING_DB_URL is not set\n"
ORIGINAL = {"unknowns": [], "next_check": "Compare the names in the tracking-api Deployment with the names the service reads: kubectl -n quayside get deployment tracking-api -o yaml"}


def reworded(next_check, unknowns=()):
    return {"unknowns": list(unknowns), "next_check": next_check}


class Wording(unittest.TestCase):
    def test_other_words_for_the_same_names_are_fine(self):
        text = "Check the variable names set on the tracking-api Deployment against what the service reads: kubectl -n quayside get deployment tracking-api -o yaml"
        self.assertEqual(wording.wording_problems(ORIGINAL, reworded(text), EVIDENCE), [])

    def test_an_identifier_that_is_not_in_the_evidence_or_the_original_is_named(self):
        problems = wording.wording_problems(ORIGINAL, reworded("Set TRACKING_URL_V2 and read tracking-api"), EVIDENCE)
        self.assertEqual(len(problems), 1)
        self.assertIn("TRACKING_URL_V2", problems[0])

    def test_an_evidence_id_that_does_not_exist_is_named(self):
        problems = wording.wording_problems(ORIGINAL, reworded("See E7 for tracking-api"), EVIDENCE)
        self.assertEqual(len(problems), 1)
        self.assertIn("E7", problems[0])

    def test_an_identifier_from_the_evidence_is_allowed_even_when_the_original_did_not_use_it(self):
        self.assertEqual(wording.wording_problems(ORIGINAL, reworded("Look for TRACKING_DB_URL in tracking-api"), EVIDENCE), [])

    def test_the_list_of_unknowns_keeps_its_length(self):
        original = {"unknowns": ["The logs are missing."], "next_check": "Collect the logs."}
        problems = wording.wording_problems(original, {"unknowns": [], "next_check": "Collect the logs."}, EVIDENCE)
        self.assertEqual(len(problems), 1)
        self.assertIn("unknowns", problems[0])

    def test_an_empty_next_check_is_a_problem(self):
        self.assertTrue(wording.wording_problems(ORIGINAL, reworded("  "), EVIDENCE))

    def test_each_invented_word_is_reported_once(self):
        problems = wording.wording_problems(ORIGINAL, reworded("A_B_C then A_B_C and X1 again X1"), EVIDENCE)
        self.assertEqual(len(problems), 2)

    def test_ordinary_words_are_not_identifiers(self):
        self.assertEqual(wording.identifiers("Check the Deployment, then read the log. Use kubectl -n x -o yaml."), set())
        self.assertEqual(wording.identifiers("tracking-api E3 TRACKING_DB_URL a/b"), {"tracking-api", "E3", "TRACKING_DB_URL", "a/b"})

    def test_a_reply_with_a_code_fence_is_read(self):
        reply = '```json\n{"unknowns": [], "next_check": "Do it."}\n```'
        self.assertEqual(wording.parse_reply(reply), {"unknowns": [], "next_check": "Do it."})

    def test_a_reply_that_is_not_json_is_refused(self):
        with self.assertRaises(ValueError):
            wording.parse_reply("Sure, here you go")


def fake_count(text):
    return len(text.split())


def record(rid, user_words, target_words):
    return {"schema": "record/1", "record_id": rid, "bundle_id": "b", "blueprint_id": "bp", "split": "train", "kind": "diagnose",
            "messages": [{"role": "system", "content": "a b"}, {"role": "user", "content": " ".join(["w"] * user_words)},
                         {"role": "assistant", "content": " ".join(["t"] * target_words)}],
            "meta": {"family": None, "case_type": "fault", "tokens_in": None, "tokens_out": None, "truncated": False,
                     "prompt_id": "p", "redacted": {}}}


class Lengths(unittest.TestCase):
    def test_tokens_in_is_system_plus_user_and_tokens_out_is_the_target(self):
        measured = dataset.with_lengths(record("a", 10, 3), fake_count)
        self.assertEqual((measured["meta"]["tokens_in"], measured["meta"]["tokens_out"]), (12, 3))

    def test_the_record_is_copied_not_changed(self):
        original = record("a", 10, 3)
        dataset.with_lengths(original, fake_count)
        self.assertIsNone(original["meta"]["tokens_in"])

    def test_the_report_names_the_longest_and_the_records_over_the_limit(self):
        rows = [dataset.with_lengths(record(f"r{n}", w, 2), fake_count) for n, w in enumerate((10, 50, 30))]
        report = dataset.lengths_report(rows, limit=40)
        self.assertEqual(report["count"], 3)
        self.assertEqual(report["longest"], {"record_id": "r1", "tokens_in": 52})
        self.assertEqual(report["median_in"], 32)
        self.assertEqual(report["over"], ["r1"])
        self.assertEqual(report["limit"], 40)


if __name__ == "__main__":
    unittest.main()
