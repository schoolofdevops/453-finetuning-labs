"""Tests for ftkit.core.dataset: deduplication keys, leakage, the grouped split, support and teaching-text checks."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import dataset
from ftkit.core.records import sha256_of_lines, to_line

RULES = [
    {"name": "time", "description": "d", "pattern": r"\d{2}:\d{2}:\d{2}", "token": "<time>"},
    {"name": "suffix", "description": "d", "pattern": r"-(?=[a-z]*[0-9])[a-z0-9]{8,10}-[a-z0-9]{5}(?![a-z0-9])", "token": "-<hash>-<id>"},
]


def answer(verdict="diagnosed", cause="config.missing-env-var", ids=("E1", "E2")):
    return {"schema": "answer/1", "verdict": verdict, "cause_code": cause if verdict == "diagnosed" else None,
            "component": {"kind": "Deployment", "name": "api", "namespace": "ns"} if verdict == "diagnosed" else None,
            "evidence_ids": list(ids), "confidence": "high", "unknowns": [], "next_check": "Look."}


def record(rid, bp="bp-001", split="train", user="[E1] events (captured at +120s)\nstart 10:00:01\n\n[E2] logs (captured at +120s)\nboom\n",
           target=None, kind="diagnose"):
    target = target or answer()
    return {"schema": "record/1", "record_id": rid, "bundle_id": rid.split(".")[0], "blueprint_id": bp, "split": split, "kind": kind,
            "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": user},
                         {"role": "assistant", "content": json.dumps(target)}],
            "meta": {"family": "config", "case_type": "fault", "tokens_in": None, "tokens_out": None, "truncated": False,
                     "prompt_id": "contract-v1", "redacted": {}}}


class Normalise(unittest.TestCase):
    def test_every_rule_is_applied_in_order(self):
        text = "api-55696df868-drpr8 started 10:00:01"
        self.assertEqual(dataset.normalise(text, RULES), "api-<hash>-<id> started <time>")

    def test_a_word_is_not_a_suffix(self):
        self.assertEqual(dataset.normalise("kube-controller-manager", RULES), "kube-controller-manager")


class DedupeKey(unittest.TestCase):
    def test_a_recapture_has_the_same_key(self):
        a = record("inc-0001.diagnose", user="[E1] events\napi-55696df868-drpr8 at 10:00:01\n")
        b = record("inc-1001.diagnose", user="[E1] events\napi-6c4bfb8b95-795ds at 11:42:09\n")
        self.assertEqual(dataset.dedupe_key(a, RULES), dataset.dedupe_key(b, RULES))

    def test_a_real_difference_changes_the_key(self):
        a = record("inc-0001.diagnose", user="[E1] events\nstarted\n")
        b = record("inc-0002.diagnose", user="[E1] events\nstopped\n")
        c = record("inc-0003.diagnose", user="[E1] events\nstarted\n", target=answer(cause="image.tag-not-found"))
        self.assertNotEqual(dataset.dedupe_key(a, RULES), dataset.dedupe_key(b, RULES))
        self.assertNotEqual(dataset.dedupe_key(a, RULES), dataset.dedupe_key(c, RULES))

    def test_the_labels_of_the_record_are_not_part_of_the_key(self):
        a = record("inc-0001.diagnose", bp="bp-001", split="train")
        b = record("inc-9999.diagnose", bp="bp-777", split="val")
        self.assertEqual(dataset.dedupe_key(a, RULES), dataset.dedupe_key(b, RULES))

    def test_the_kind_is_part_of_the_key(self):
        a = record("inc-0001.diagnose")
        b = record("inc-0001.rca", kind="rca")
        self.assertNotEqual(dataset.dedupe_key(a, RULES), dataset.dedupe_key(b, RULES))

    def test_the_key_is_a_hex_digest(self):
        self.assertRegex(dataset.dedupe_key(record("inc-0001.diagnose"), RULES), r"^[0-9a-f]{64}$")


class Duplicates(unittest.TestCase):
    def test_groups_hold_two_or_more_records_in_file_order(self):
        records = [record("inc-0001.diagnose", user="x 10:00:01"), record("inc-0002.diagnose", user="other"),
                   record("inc-1001.diagnose", user="x 11:11:11"), record("inc-1101.diagnose", user="x 12:12:12")]
        key = lambda r: dataset.dedupe_key(r, RULES)
        groups = dataset.duplicate_groups(records, key)
        self.assertEqual([[r["record_id"] for r in g] for g in groups], [["inc-0001.diagnose", "inc-1001.diagnose", "inc-1101.diagnose"]])

    def test_no_groups_when_nothing_repeats(self):
        records = [record("inc-0001.diagnose", user="a"), record("inc-0002.diagnose", user="b")]
        self.assertEqual(dataset.duplicate_groups(records, lambda r: dataset.dedupe_key(r, RULES)), [])


class Leaks(unittest.TestCase):
    def test_a_blueprint_in_two_splits_is_reported_with_its_records(self):
        records = [record("a.diagnose", bp="bp-001", split="train"), record("b.diagnose", bp="bp-001", split="val"),
                   record("c.diagnose", bp="bp-002", split="train"), record("d.diagnose", bp="bp-002", split="train")]
        self.assertEqual(dataset.leaks(records, "blueprint_id"), {"bp-001": {"train": ["a.diagnose"], "val": ["b.diagnose"]}})

    def test_a_clean_split_reports_nothing(self):
        records = [record("a.diagnose", bp="bp-001", split="train"), record("b.diagnose", bp="bp-002", split="val")]
        self.assertEqual(dataset.leaks(records, "blueprint_id"), {})


class GroupedSplit(unittest.TestCase):
    def records(self, groups=12, per=2):
        return [record(f"inc-{g:02d}{n}.diagnose", bp=f"bp-{g:03d}", split="train") for g in range(1, groups + 1) for n in range(per)]

    def test_whole_groups_go_to_one_split(self):
        result = dataset.grouped_split(self.records(), "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        self.assertEqual(list(result), ["train", "val"])
        self.assertEqual({r["blueprint_id"] for r in result["train"]} & {r["blueprint_id"] for r in result["val"]}, set())
        self.assertEqual(len({r["blueprint_id"] for r in result["train"]}), 9)
        self.assertEqual(len({r["blueprint_id"] for r in result["val"]}), 3)

    def test_every_record_is_placed_once_and_labelled_with_its_split(self):
        records = self.records()
        result = dataset.grouped_split(records, "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        placed = [r["record_id"] for name in result for r in result[name]]
        self.assertEqual(sorted(placed), sorted(r["record_id"] for r in records))
        for name, rows in result.items():
            self.assertTrue(all(r["split"] == name for r in rows))

    def test_records_keep_the_order_they_came_in(self):
        records = self.records()
        result = dataset.grouped_split(records, "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        order = {r["record_id"]: i for i, r in enumerate(records)}
        for rows in result.values():
            self.assertEqual([order[r["record_id"]] for r in rows], sorted(order[r["record_id"]] for r in rows))

    def test_the_input_is_not_changed(self):
        records = self.records()
        before = copy.deepcopy(records)
        dataset.grouped_split(records, "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        self.assertEqual(records, before)

    def test_the_same_seed_gives_the_same_split_and_another_seed_a_different_one(self):
        a = dataset.grouped_split(self.records(), "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        b = dataset.grouped_split(self.records(), "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        c = dataset.grouped_split(self.records(), "blueprint_id", {"train": 0.75, "val": 0.25}, 7)
        ids = lambda x: [r["record_id"] for r in x["val"]]
        self.assertEqual(ids(a), ids(b))
        self.assertNotEqual(ids(a), ids(c))

    def test_the_order_is_sorted_names_then_a_seeded_shuffle(self):
        import random
        groups = sorted(f"bp-{g:03d}" for g in range(1, 13))
        random.Random(453).shuffle(groups)
        result = dataset.grouped_split(self.records(), "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        self.assertEqual({r["blueprint_id"] for r in result["train"]}, set(groups[:9]))
        self.assertEqual({r["blueprint_id"] for r in result["val"]}, set(groups[9:]))


class GroupedSplitThreeWays(unittest.TestCase):
    def test_each_split_takes_its_share_of_the_total_not_of_what_is_left(self):
        records = [record(f"r{g:02d}.diagnose", bp=f"bp-{g:03d}") for g in range(1, 11)]
        result = dataset.grouped_split(records, "blueprint_id", {"train": 0.6, "val": 0.2, "test": 0.2}, 453)
        self.assertEqual([len(result[n]) for n in ("train", "val", "test")], [6, 2, 2])


class CheckSplitResult(unittest.TestCase):
    def test_a_good_result_has_no_problems(self):
        records = [record("a.diagnose", bp="bp-001"), record("b.diagnose", bp="bp-002")]
        result = {"train": [{**records[0], "split": "train"}], "val": [{**records[1], "split": "val"}]}
        self.assertEqual(dataset.check_split_result(records, result, "blueprint_id"), [])

    def test_a_group_in_two_splits_is_named(self):
        records = [record("a.diagnose", bp="bp-001"), record("b.diagnose", bp="bp-001")]
        result = {"train": [{**records[0], "split": "train"}], "val": [{**records[1], "split": "val"}]}
        problems = dataset.check_split_result(records, result, "blueprint_id")
        self.assertEqual(len(problems), 1)
        self.assertIn("bp-001", problems[0])
        self.assertIn("train", problems[0])
        self.assertIn("val", problems[0])

    def test_a_lost_record_and_a_repeated_record_are_named(self):
        records = [record("a.diagnose", bp="bp-001"), record("b.diagnose", bp="bp-002")]
        lost = {"train": [{**records[0], "split": "train"}], "val": []}
        self.assertTrue(any("b.diagnose" in p for p in dataset.check_split_result(records, lost, "blueprint_id")))
        twice = {"train": [{**records[0], "split": "train"}, {**records[0], "split": "train"}, {**records[1], "split": "train"}], "val": []}
        self.assertTrue(any("a.diagnose" in p for p in dataset.check_split_result(records, twice, "blueprint_id")))

    def test_a_record_whose_split_field_disagrees_is_named(self):
        records = [record("a.diagnose", bp="bp-001")]
        result = {"train": [{**records[0], "split": "val"}]}
        self.assertTrue(dataset.check_split_result(records, result, "blueprint_id"))


CAUSES = [{"cause_code": "config.missing-env-var", "signs": [{"pattern": "boom", "describes": "the word boom in the logs"}]}]


class Support(unittest.TestCase):
    def test_an_answer_with_a_sign_in_a_cited_item_is_supported(self):
        status, problem = dataset.support_problem(record("a.diagnose", target=answer(ids=("E2",))), CAUSES)
        self.assertEqual((status, problem), ("supported", None))

    def test_a_sign_in_an_item_the_answer_does_not_cite_does_not_count(self):
        status, problem = dataset.support_problem(record("a.diagnose", target=answer(ids=("E1",))), CAUSES)
        self.assertEqual(status, "unsupported")
        self.assertIn("config.missing-env-var", problem)
        self.assertIn("E1", problem)
        self.assertIn("the word boom in the logs", problem)

    def test_a_cause_with_no_rule_is_unchecked_not_supported(self):
        status, _ = dataset.support_problem(record("a.diagnose", target=answer(cause="storage.claim-not-found")), CAUSES)
        self.assertEqual(status, "unchecked")

    def test_only_diagnoses_are_checked(self):
        self.assertEqual(dataset.support_problem(record("a.diagnose", target=answer("healthy")), CAUSES)[0], "skipped")
        self.assertEqual(dataset.support_problem(record("a.rca", kind="rca"), CAUSES)[0], "skipped")

    def test_an_answer_that_is_not_json_is_skipped_here(self):
        bad = record("a.diagnose")
        bad["messages"][2]["content"] = "not json"
        self.assertEqual(dataset.support_problem(bad, CAUSES)[0], "skipped")


class Teaching(unittest.TestCase):
    def test_a_whole_line_of_a_teaching_file_in_a_record_is_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "inc-0001" / "teaching"
            folder.mkdir(parents=True)
            line = "The service exits at startup because the variable it reads is never defined."
            (folder / "explanation.md").write_text(f"# Title\n\n- **{line}**\nshort line\n")
            lines = dataset.teaching_lines(tmp)
            self.assertIn(line, lines)
            self.assertNotIn("short line", lines)
            leaky = record("a.diagnose", user=f"[E1] events\n{line}\n")
            self.assertEqual(dataset.teaching_leaks([record("b.diagnose"), leaky], lines), {"a.diagnose": [line]})

    def test_a_missing_folder_gives_no_lines(self):
        self.assertEqual(dataset.teaching_lines("/no/such/folder"), [])


class DatasetDoc(unittest.TestCase):
    def test_counts_hashes_and_blueprints(self):
        train = [record("a.diagnose", bp="bp-001", split="train"), record("b.diagnose", bp="bp-001", split="train")]
        val = [record("c.diagnose", bp="bp-002", split="val")]
        doc = dataset.dataset_doc("practice", "k8s-rca", {"train": train, "val": val}, "records.jsonl", "blueprint_id")
        self.assertEqual(doc["schema"], "dataset/1")
        self.assertEqual(doc["counts"], {"train": 2, "val": 1, "test": 0})
        self.assertEqual(doc["blueprints"], {"train": 1, "val": 1})
        self.assertEqual(doc["sha256"]["train"], sha256_of_lines([to_line(r) for r in train]))
        self.assertEqual(doc["built_from"], "records.jsonl")


if __name__ == "__main__":
    unittest.main()
