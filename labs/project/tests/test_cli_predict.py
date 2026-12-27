"""Tests for `ft predict`, `ft prompt` and `ft report`: exit codes, files and output, in process (module 9)."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakeserver import FakeServer  # noqa: E402

from ftkit import cli  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402

LABS = Path(__file__).resolve().parents[2]
TASK = LABS / "project" / "tasks" / "k8s-rca"


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def answer_for(bundle):
    return json.loads((LABS / "shared" / "bundles" / "val" / bundle / "reference" / "answer.json").read_text())["answer"]


def reply(text):
    return (200, {"choices": [{"message": {"content": text}}]})


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class Predict(Tmp):
    def go(self, text, *extra, system="B0"):
        with FakeServer({("POST", "/v1/chat/completions"): reply(text)}) as srv, \
                mock.patch("ftkit.cli.server_url", return_value=srv.url):
            result = run("predict", "--system", system, "--split", "val", "--bundle", "inc-7001", "--bundle", "inc-7002",
                         "--out", str(self.dir), *extra)
            self.requests = srv.requests
        return result

    def files(self, folder):
        return sorted((self.dir / folder).glob("*"))

    def test_prose_is_written_as_invalid_predictions_with_exit_0(self):
        code, out, _ = self.go("The pod is crashing.")
        self.assertEqual(code, 0, out)
        (pred,) = self.files("predictions")
        self.assertRegex(pred.name, r"^B0-val-\d{8}T\d{6}-[0-9a-f]{4}\.jsonl$")
        lines = [json.loads(l) for l in pred.read_text().splitlines()]
        self.assertEqual([l["record_id"] for l in lines], ["inc-7001.diagnose", "inc-7002.diagnose"])
        self.assertFalse(any(l["valid"] for l in lines))
        for line in lines:
            self.assertEqual(validate(line, load_schema("prediction/1")), [])
        self.assertIn("0 of 2", out)

    def test_a_valid_answer_is_marked_valid(self):
        good = answer_for("inc-7001")
        code, _, _ = self.go(json.dumps(good), "--bundle", "inc-7003")
        self.assertEqual(code, 0)
        lines = [json.loads(l) for l in self.files("predictions")[0].read_text().splitlines()]
        self.assertTrue(lines[0]["valid"])
        self.assertEqual(lines[0]["output"], good)

    def test_manifest_records_the_settings_the_prompt_and_the_records(self):
        self.go("x", system="B1")
        (manifest_file,) = self.files("runs")
        m = json.loads(manifest_file.read_text())
        pins = json.loads((LABS / "pins.json").read_text())
        self.assertEqual((m["kind"], m["system"], m["evidence"], m["module"]), ("predict", "B1", "measured", "m9"))
        self.assertEqual(m["decoding"], {**pins["decoding"], "seed": pins["seed"]})
        self.assertEqual(m["limits"], pins["limits"])
        self.assertEqual(m["prompt"]["id"], "engineered-v1")
        text = (TASK / "prompts" / "engineered-v1.md").read_text().strip()
        self.assertEqual(m["prompt"]["sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(m["model"]["key"], "base")
        self.assertEqual(m["dataset"]["records"], 2)
        self.assertEqual(m["dataset"]["split"], "val")
        self.assertEqual(manifest_file.stem, m["run_id"])
        self.assertIn(m["run_id"], self.files("predictions")[0].name)

    def test_the_request_carries_the_pinned_decoding_settings_and_the_system_prompt(self):
        self.go("x")
        body = self.requests[0]["body"]
        self.assertEqual((body["temperature"], body["top_p"], body["seed"], body["max_tokens"]), (0, 1, 453, 512))
        self.assertEqual(body["messages"][0]["content"], (TASK / "prompts" / "plain-v1.md").read_text().strip())

    def test_a_prompt_file_replaces_the_systems_prompt_and_is_recorded(self):
        mine = self.dir / "mine.md"
        mine.write_text("MY PROMPT\n")
        self.go("x", "--prompt-file", str(mine), system="B1")
        self.assertEqual(self.requests[0]["body"]["messages"][0]["content"], "MY PROMPT")
        m = json.loads(self.files("runs")[0].read_text())
        self.assertEqual((m["prompt"]["id"], m["prompt"]["file"]), ("mine", str(mine)))

    def test_limit_takes_the_first_incidents_only(self):
        code, _, _ = self.go("x", "--limit", "1")
        self.assertEqual(code, 0)
        self.assertEqual(len(self.files("predictions")[0].read_text().splitlines()), 1)

    def test_whole_split_runs_every_validation_incident(self):
        with FakeServer({("POST", "/v1/chat/completions"): reply("x")}) as srv, \
                mock.patch("ftkit.cli.server_url", return_value=srv.url):
            code, out, _ = run("predict", "--system", "B0", "--split", "val", "--out", str(self.dir), "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["records"], 30)
        self.assertEqual(len(self.files("predictions")[0].read_text().splitlines()), 30)

    def test_no_server_is_exit_2_and_nothing_is_written(self):
        with mock.patch("ftkit.cli.server_url", return_value="http://127.0.0.1:9"):
            code, _, err = run("predict", "--system", "B0", "--split", "val", "--bundle", "inc-7001", "--out", str(self.dir))
        self.assertEqual(code, 2)
        self.assertIn("ft serve", err)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_unknown_system_is_exit_2_and_names_the_known_ones(self):
        code, _, err = run("predict", "--system", "Z9", "--split", "val", "--out", str(self.dir))
        self.assertEqual(code, 2)
        self.assertIn("B0", err)

    def test_the_test_set_stays_sealed(self):
        code, _, err = run("predict", "--system", "B0", "--split", "test", "--out", str(self.dir))
        self.assertEqual(code, 2)
        self.assertIn("sealed", err)

    def test_an_incident_of_another_split_is_refused(self):
        code, _, err = run("predict", "--system", "B0", "--split", "val", "--bundle", "inc-0001", "--out", str(self.dir))
        self.assertEqual(code, 2)
        self.assertIn("train", err)

    def test_the_scorer_reads_what_predict_wrote(self):
        self.go(json.dumps(answer_for("inc-7001")), "--limit", "1")
        pred = self.files("predictions")[0]
        code, out, _ = run("eval", "--pred", str(pred), "--split", "val")
        self.assertEqual(code, 0, out)
        self.assertIn("1 records", out)


class PromptCommands(Tmp):
    def test_example_prints_the_excerpt_and_the_reviewed_answer(self):
        code, out, _ = run("prompt", "example", "--bundle", "inc-0003", "--items", "E2,E3", "--match", "Selector|Labels")
        self.assertEqual(code, 0, out)
        self.assertTrue(out.startswith("Example (from inc-0003)\nEvidence (excerpt):\n[E2]"))
        self.assertIn("Answer:\n{", out)

    def test_example_refuses_an_answer_the_excerpt_cannot_support(self):
        code, _, err = run("prompt", "example", "--bundle", "inc-0003", "--items", "E2")
        self.assertEqual(code, 1)
        self.assertIn("E3", err)

    def test_check_passes_a_clean_prompt_and_lists_the_examples(self):
        _, ex1, _ = run("prompt", "example", "--bundle", "inc-0003", "--items", "E2,E3", "--match", "Selector|Labels")
        prompt = self.dir / "p.md"
        prompt.write_text("Rules.\n\n" + ex1)
        code, out, _ = run("prompt", "check", str(prompt))
        self.assertEqual(code, 0, out)
        self.assertIn("inc-0003", out)

    def test_check_fails_a_prompt_with_a_validation_incident_and_names_it(self):
        _, ex, _ = run("prompt", "example", "--bundle", "inc-7001", "--items", "E3,E4")
        prompt = self.dir / "leak.md"
        prompt.write_text("Rules.\n\n" + ex)
        code, out, _ = run("prompt", "check", str(prompt))
        self.assertEqual(code, 1)
        self.assertIn("inc-7001", out)

    def test_check_json_is_one_object(self):
        prompt = self.dir / "p.md"
        prompt.write_text("no examples here")
        code, out, _ = run("prompt", "check", str(prompt), "--json")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["examples"], [])

    def test_check_missing_file_is_exit_2(self):
        self.assertEqual(run("prompt", "check", str(self.dir / "nope.md"))[0], 2)


class Report(Tmp):
    def test_families_prints_the_table(self):
        doc = {"schema": "scores/1", "system": "B1", "split": "val", "n": 3, "by_family": {"config": {"n": 3, "joint_accuracy": 1.0}},
               "counts": {"joint_accuracy": [3, 3], "valid_rate": [3, 3]}}
        path = self.dir / "s.json"
        path.write_text(json.dumps(doc))
        code, out, _ = run("report", "families", str(path))
        self.assertEqual(code, 0)
        self.assertIn("config", out)
        self.assertIn("3 of 3", out)

    def test_unreadable_file_is_exit_2(self):
        self.assertEqual(run("report", "families", str(self.dir / "nope.json"))[0], 2)


if __name__ == "__main__":
    unittest.main()
