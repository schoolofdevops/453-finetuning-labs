"""Tests for the retrieval core: passages, the FTS5 index, the leak check, the query rule (module 10)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core import retrieval

LABS = Path(__file__).resolve().parents[2]


def page(*sections):
    body = "---\ntitle: x\n---\n{{< note >}}\n" + "".join(f"\n## {h}\n{t}\n" for h, t in sections)
    return body


FILLER = " The kubelet reports the state of the container to the control plane. " * 4


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.docs = self.dir / "docs"
        self.docs.mkdir()
        (self.docs / "a.md").write_text(page(("Probes", "A readiness probe on the wrong port keeps a pod out of the endpoints." + FILLER),
                                             ("Memory", "A container over its memory limit is OOMKilled with exit code 137." + FILLER),
                                             ("Tiny", "short")), encoding="utf-8")
        (self.docs / "b.md").write_text(page(("Storage", "A claim that does not exist leaves the pod pending." + FILLER)), encoding="utf-8")


class Passages(Tmp):
    def test_split_on_headings_drop_front_matter_shortcodes_and_short_pieces(self):
        found = retrieval.passages(self.docs)
        self.assertEqual([p["id"] for p in found], ["a#1", "a#2", "b#1"])
        self.assertEqual(found[0]["heading"], "Probes")
        self.assertNotIn("{{<", found[0]["text"])
        self.assertNotIn("title: x", found[0]["text"])

    def test_a_heading_shortcode_becomes_its_word(self):
        (self.docs / "c.md").write_text(page(("{{% heading \"whatsnext\" %}}", "Read the next page." + FILLER)), encoding="utf-8")
        self.assertEqual([p["heading"] for p in retrieval.passages(self.docs) if p["doc"] == "c.md"], ["whatsnext"])

    def test_no_documents_is_an_error(self):
        with self.assertRaises(KitError):
            retrieval.passages(self.dir)


class Index(Tmp):
    def build(self, name="i.sqlite"):
        return retrieval.build_index(retrieval.passages(self.docs), self.dir / name)

    def test_build_returns_count_and_a_stable_hash(self):
        a, b = self.build("a.sqlite"), self.build("b.sqlite")
        self.assertEqual(a["passages"], 3)
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertRegex(a["sha256"], r"^[0-9a-f]{64}$")

    def test_search_ranks_by_bm25_and_is_deterministic(self):
        self.build()
        hits = retrieval.search(self.dir / "i.sqlite", "memory limit OOMKilled", k=2)
        self.assertEqual(hits[0]["id"], "a#2")
        self.assertEqual(hits, retrieval.search(self.dir / "i.sqlite", "memory limit OOMKilled", k=2))

    def test_query_with_punctuation_does_not_break_fts(self):
        self.build()
        hits = retrieval.search(self.dir / "i.sqlite", 'Warning: "pod/x" -> (failed) AND NOT * OR', k=3)
        self.assertIsInstance(hits, list)

    def test_empty_query_returns_nothing(self):
        self.build()
        self.assertEqual(retrieval.search(self.dir / "i.sqlite", "!!! ??", k=3), [])

    def test_missing_index_is_an_error(self):
        with self.assertRaises(KitError):
            retrieval.search(self.dir / "none.sqlite", "memory", k=3)

    def test_format_caps_each_passage(self):
        self.build()
        hits = retrieval.search(self.dir / "i.sqlite", "memory", k=1)
        text = retrieval.format_passages(hits, max_chars=50)
        self.assertIn("[a#2]", text)
        self.assertLessEqual(max(len(l) for l in text.splitlines() if not l.startswith("[")), 50)


class Leak(Tmp):
    def bundle(self, root, name="inc-9"):
        folder = Path(root) / name
        (folder / "evidence").mkdir(parents=True, exist_ok=True)
        (folder / "reference").mkdir(exist_ok=True)
        (folder / "bundle.json").write_text(json.dumps({"bundle_id": name, "blueprint_id": "bp-q1", "split": "val"}))
        (folder / "evidence" / "evidence.json").write_text(json.dumps({"items": [{"id": "E1", "kind": "logs", "path": "E1.txt", "captured_s": 1}]}))
        (folder / "evidence" / "E1.txt").write_text("a long distinctive log line that only this recorded incident contains\n")
        (folder / "reference" / "answer.json").write_text(json.dumps({"answer": {"cause_code": "config.missing-env-var", "next_check": "describe the pod and read the previous container log"}}))
        return folder.parent

    def problems(self, text):
        (self.docs / "c.md").write_text(page(("Leak", text + FILLER)), encoding="utf-8")
        return retrieval.leak_problems(retrieval.passages(self.docs), [self.bundle(self.dir / "bundles")])

    def test_clean_corpus_has_no_problem(self):
        self.assertEqual(self.problems("Nothing recorded here."), [])

    def test_incident_id_and_blueprint_id(self):
        out = self.problems("See inc-9 and bp-q1.")
        self.assertTrue(any("inc-9" in p for p in out) and any("bp-q1" in p for p in out))

    def test_evidence_line_unique_to_an_incident(self):
        out = self.problems("a long distinctive log line that only this recorded incident contains")
        self.assertTrue(any("evidence line" in p and "c#1" in p for p in out))

    def test_reference_answer_text(self):
        out = self.problems("Cause: config.missing-env-var")
        self.assertTrue(any("reference answer" in p for p in out))
        out = self.problems("describe the pod and read the previous container log")
        self.assertTrue(any("reference answer" in p for p in out))


class Query(unittest.TestCase):
    ITEMS = [{"id": "E1", "kind": "events", "text": "52s Normal Scheduled pod/x ok\n10s Warning Failed pod/x Error: secret \"db\" not found\n"},
             {"id": "E3", "kind": "logs", "text": "starting\nfatal: DB_HOST is not set\n"}]

    def test_whole_evidence(self):
        self.assertIn("Scheduled", retrieval.whole_query(self.ITEMS))

    def test_error_lines_keep_only_matching_lines(self):
        q = retrieval.error_query(self.ITEMS, ["Warning", "fatal"])
        self.assertIn("DB_HOST", q)
        self.assertNotIn("Scheduled", q)

    def test_no_match_falls_back_to_nothing_not_everything(self):
        self.assertEqual(retrieval.error_query(self.ITEMS, ["zzz"]).strip(), "")


if __name__ == "__main__":
    unittest.main()
