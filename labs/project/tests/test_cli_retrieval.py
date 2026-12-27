"""Tests for `ft index`, `ft tools`, `ft report gap` and the retrieval and tool systems of `ft predict` (module 10)."""
import contextlib
import io
import json
import shutil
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
DOCS = LABS / "shared" / "docs"


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.index = self.dir / "index.sqlite"


class Index(Tmp):
    def test_build_the_real_corpus_is_clean(self):
        code, out, err = run("index", "build", "--out", str(self.index))
        self.assertEqual(code, 0, out + err)
        self.assertIn("leak check: clean", out)
        self.assertRegex(out, r"\d+ passages from 12 documents")
        self.assertTrue(self.index.is_file())

    def test_a_corpus_with_an_answer_is_refused_with_exit_1_and_no_index(self):
        docs = self.dir / "docs"
        shutil.copytree(DOCS, docs)
        (docs / "leak.md").write_text("# Leak\nFor inc-7001 the cause is config.missing-env-var. " + "pad " * 80, encoding="utf-8")
        code, out, err = run("index", "build", "--docs", str(docs), "--out", str(self.index))
        self.assertEqual(code, 1)
        self.assertIn("inc-7001", out)
        self.assertFalse(self.index.exists())

    def test_no_documents_is_exit_2(self):
        code, _, err = run("index", "build", "--docs", str(self.dir), "--out", str(self.index))
        self.assertEqual(code, 2)

    def test_search_prints_ids_and_is_repeatable(self):
        run("index", "build", "--out", str(self.index))
        a = run("index", "search", "readiness probe failed", "--index", str(self.index))
        b = run("index", "search", "readiness probe failed", "--index", str(self.index))
        self.assertEqual(a[0], 0)
        self.assertEqual(a, b)
        self.assertRegex(a[1], r"1\. \[[a-z0-9-]+#\d+\]")

    def test_search_a_bundle_with_the_starter_query_and_with_the_error_rule(self):
        run("index", "build", "--out", str(self.index))
        code, out, _ = run("index", "search", "--bundle", "inc-7001", "--index", str(self.index))
        self.assertEqual(code, 0)
        self.assertIn("query: error lines of the evidence", out)
        impl = self.dir / "q.py"
        impl.write_text("def make_query(items):\n    return 'environment variable not set'\n", encoding="utf-8")
        code, out, _ = run("index", "search", "--bundle", "inc-7001", "--query-impl", str(impl), "--index", str(self.index))
        self.assertEqual(code, 0)
        self.assertIn("environment", out)

    def test_search_without_an_index_is_exit_2(self):
        self.assertEqual(run("index", "search", "x", "--index", str(self.index))[0], 2)


class Tools(unittest.TestCase):
    def test_list(self):
        code, out, _ = run("tools", "list")
        self.assertEqual(code, 0)
        for name in ("find_error_lines", "pod_status", "event_reasons"):
            self.assertIn(name, out)

    def test_run_one_on_a_bundle(self):
        code, out, _ = run("tools", "run", "pod_status", "--bundle", "inc-7001")
        self.assertEqual(code, 0)
        self.assertIn("[E2]", out)

    def test_unknown_tool_is_exit_2(self):
        self.assertEqual(run("tools", "run", "nope", "--bundle", "inc-7001")[0], 2)

    def test_a_file_that_breaks_the_read_only_rule_is_exit_1(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        f = Path(tmp.name) / "h.py"
        f.write_text("import subprocess\ndef a(items):\n    return 'x'\nTOOLS = {'a': a}\n", encoding="utf-8")
        code, out, _ = run("tools", "run", "a", "--bundle", "inc-7001", "--file", str(f))
        self.assertEqual(code, 1)
        self.assertIn("subprocess", out)


def reply(text):
    return (200, {"choices": [{"message": {"content": text}}]})


class Predict(Tmp):
    def go(self, system, *extra):
        run("index", "build", "--out", str(self.index))
        with FakeServer({("POST", "/v1/chat/completions"): reply("not json")}) as srv, \
                mock.patch("ftkit.cli.server_url", return_value=srv.url):
            result = run("predict", "--system", system, "--split", "val", "--bundle", "inc-7001", "--out", str(self.dir / "w"),
                         "--index", str(self.index), "--module", "m10", *extra)
            self.user = srv.requests[0]["body"]["messages"][1]["content"]
        return result

    def manifest(self):
        (f,) = (self.dir / "w" / "runs").glob("*.json")
        return json.loads(f.read_text())

    def test_b2_adds_passages_and_records_the_index(self):
        code, out, err = self.go("B2")
        self.assertEqual(code, 0, out + err)
        self.assertIn("Reference passages", self.user)
        self.assertNotIn("[tool ", self.user)
        m = self.manifest()
        self.assertEqual(m["retrieval"]["k"], 3)
        self.assertRegex(m["retrieval"]["index_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(m["tools"], [])

    def test_b3_adds_tool_results_and_lists_the_tools(self):
        code, out, err = self.go("B3")
        self.assertEqual(code, 0, out + err)
        self.assertIn("[tool find_error_lines]", self.user)
        self.assertNotIn("Reference passages", self.user)
        m = self.manifest()
        self.assertIsNone(m["retrieval"])
        self.assertEqual([t["name"] for t in m["tools"]], ["find_error_lines", "pod_status", "event_reasons"])

    def test_b4_adds_both_and_the_evidence_comes_first(self):
        code, _, _ = self.go("B4")
        self.assertEqual(code, 0)
        self.assertLess(self.user.index("[E1]"), self.user.index("Reference passages"))
        self.assertLess(self.user.index("Reference passages"), self.user.index("[tool "))

    def test_a_retrieval_system_without_an_index_is_exit_2(self):
        code, _, err = run("predict", "--system", "B2", "--split", "val", "--bundle", "inc-7001", "--out", str(self.dir / "w"),
                           "--index", str(self.dir / "none.sqlite"))
        self.assertEqual(code, 2)
        self.assertIn("index", err)

    def test_b1_is_unchanged(self):
        code, _, _ = self.go("B1")
        self.assertEqual(code, 0)
        self.assertNotIn("Reference passages", self.user)
        self.assertIsNone(self.manifest()["retrieval"])


class Gap(Tmp):
    def score(self, system, right):
        doc = {"schema": "scores/1", "run_id": "r", "system": system, "split": "val", "n": 30, "metrics": {},
               "counts": {"joint_accuracy": [right, 24]}, "by_family": {}}
        path = self.dir / f"{system}.json"
        path.write_text(json.dumps(doc))
        return str(path)

    def test_gap_names_the_best_system_and_the_criterion(self):
        code, out, _ = run("report", "gap", self.score("B1", 7), self.score("B4", 9))
        self.assertEqual(code, 0)
        self.assertIn("0.75", out)
        self.assertIn("provisional", out)
        self.assertRegex(out, r"B4\s+9 of 24\s+0\.38\s+0\.38")
        self.assertIn("best system: B4", out)

    def test_decision_check_matches_the_scores(self):
        s = [self.score("B1", 7), self.score("B4", 9)]
        good = self.dir / "d.json"
        good.write_text(json.dumps({"schema": "go-decision/1", "decision": "go", "reason": "the gap is large", "best_system": "B4",
                                    "best_joint_accuracy": 0.375, "criterion_value": 0.75, "gap": 0.375, "criteria_provisional": True,
                                    "n_incidents": 30}))
        self.assertEqual(run("report", "decision", str(good), *s)[0], 0)
        bad = json.loads(good.read_text())
        bad["best_joint_accuracy"] = 0.9
        good.write_text(json.dumps(bad))
        code, out, _ = run("report", "decision", str(good), *s)
        self.assertEqual(code, 1)
        self.assertIn("best_joint_accuracy", out)


if __name__ == "__main__":
    unittest.main()
