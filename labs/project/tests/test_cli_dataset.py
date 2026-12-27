"""Tests for `ft data check|dedupe|split|negative|sources|card|lengths|reword|reword-check`: exit codes and output, in process."""
import contextlib
import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ftkit import cli
from ftkit.core import dataset

from fakeserver import FakeServer

LABS = Path(__file__).resolve().parents[2]
SEED = LABS / "shared" / "bundles" / "seed"


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, records):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))


def recapture(record, new_id, split=None):
    """The same incident captured again: another Pod suffix, address and time."""
    copy_ = copy.deepcopy(record)
    user = copy_["messages"][1]["content"]
    user = re.sub(r"10\.244\.0\.(\d+)", lambda m: f"10.244.0.{int(m.group(1)) + 20}", user)
    user = re.sub(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:)\d{2}", r"\g<1>59", user)
    user = user.replace("795ds", "zz9zz")
    copy_["messages"][1]["content"] = user
    copy_["record_id"] = new_id
    copy_["bundle_id"] = new_id.split(".")[0]
    if split:
        copy_["split"] = split
    return copy_


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.seed = self.dir / "seed.jsonl"
        code, _, _ = run("data", "build", "--out", str(self.seed))
        assert code == 0
        self.records = read(self.seed)

    def file(self, name, records):
        path = self.dir / name
        write(path, records)
        return str(path)


class Check(Base):
    def test_the_twelve_recorded_incidents_pass_every_check(self):
        code, out, _ = run("data", "check", str(self.seed))
        self.assertEqual(code, 0, out)
        self.assertIn("records: 12 checked, 0 invalid", out)
        self.assertIn("support: all 10 diagnoses are supported by their evidence", out)
        self.assertIn("duplicates: none found among 12 records", out)
        self.assertIn("split: no blueprint is in more than one split", out)
        self.assertIn("teaching: no teaching text found in 12 records", out)
        self.assertIn("all checks passed", out)

    def test_an_answer_the_evidence_does_not_support_is_named(self):
        records = copy.deepcopy(self.records)
        target = next(r for r in records if r["bundle_id"] == "inc-0006")
        answer = json.loads(target["messages"][2]["content"])
        answer["cause_code"] = "resources.memory-limit-too-low"
        target["messages"][2]["content"] = json.dumps(answer)
        code, out, _ = run("data", "check", self.file("a.jsonl", records))
        self.assertEqual(code, 1)
        self.assertIn("support: 1 of 10 diagnoses is not supported by its evidence", out)
        self.assertIn("inc-0006.diagnose", out)
        self.assertIn("OOMKilled", out)
        self.assertIn("1 problem", out)

    def test_duplicates_are_found_and_the_ones_across_splits_are_marked(self):
        records = self.records + [recapture(self.records[0], "inc-1001.diagnose", split="val"), recapture(self.records[0], "inc-1101.diagnose")]
        code, out, _ = run("data", "check", self.file("a.jsonl", records), "--only", "duplicates")
        self.assertEqual(code, 1)
        self.assertIn("duplicates: 1 group, 2 extra records (1 group across splits)", out)
        self.assertIn("inc-0001.diagnose (train), inc-1001.diagnose (val), inc-1101.diagnose (train)", out)
        self.assertNotIn("support:", out)

    def test_a_key_of_your_own_is_used(self):
        records = self.records + [recapture(self.records[0], "inc-1001.diagnose")]
        path = self.dir / "mine.py"
        path.write_text("import hashlib\ndef dedupe_key(record):\n    return hashlib.sha256(record['messages'][1]['content'].encode()).hexdigest()\n")
        code, out, _ = run("data", "check", self.file("a.jsonl", records), "--only", "duplicates", "--impl", str(path))
        self.assertEqual(code, 0)
        self.assertIn("duplicates: none found among 13 records", out)
        code, out, _ = run("data", "check", self.file("a.jsonl", records), "--only", "duplicates")
        self.assertEqual(code, 1)

    def test_a_key_that_is_missing_or_raises_is_a_setup_problem(self):
        path = self.dir / "mine.py"
        path.write_text("x = 1\n")
        code, _, err = run("data", "check", str(self.seed), "--impl", str(path))
        self.assertEqual(code, 2)
        self.assertIn("no function named dedupe_key", err)
        path.write_text("def dedupe_key(record):\n    raise ValueError('boom')\n")
        code, _, err = run("data", "check", str(self.seed), "--impl", str(path))
        self.assertEqual(code, 2)
        self.assertIn("dedupe_key() in", err)
        path.write_text("def dedupe_key(record):\n    return 7\n")
        code, _, err = run("data", "check", str(self.seed), "--impl", str(path))
        self.assertEqual(code, 2)
        self.assertIn("must return a string", err)

    def test_a_blueprint_in_two_splits_is_a_leak(self):
        records = copy.deepcopy(self.records)
        records[1]["blueprint_id"] = records[0]["blueprint_id"]
        records[1]["split"] = "val"
        code, out, _ = run("data", "check", self.file("a.jsonl", records), "--only", "split")
        self.assertEqual(code, 1)
        self.assertIn("split: 1 blueprint is in more than one split", out)
        self.assertIn("bp-001: train 1, val 1", out)

    def test_two_files_are_checked_together(self):
        a = self.file("train.jsonl", self.records[:6])
        b = self.file("val.jsonl", [recapture(self.records[0], "inc-1001.diagnose", split="val")])
        code, out, _ = run("data", "check", a, b)
        self.assertEqual(code, 1)
        self.assertIn("across splits", out)
        self.assertIn("1 group across splits", out)

    def test_a_line_of_a_teaching_file_in_a_record_is_found(self):
        line = next(iter(dataset.teaching_lines(SEED)))
        records = copy.deepcopy(self.records)
        records[0]["messages"][1]["content"] += "\n" + line
        code, out, _ = run("data", "check", self.file("a.jsonl", records), "--only", "teaching")
        self.assertEqual(code, 1)
        self.assertIn("teaching: 1 record holds a line of a teaching file", out)
        self.assertIn("inc-0001.diagnose", out)

    def test_a_record_that_cites_evidence_it_does_not_hold_and_a_broken_line_are_named(self):
        records = copy.deepcopy(self.records)
        records[0]["messages"][1]["content"] = records[0]["messages"][1]["content"].split("[E4]")[0]
        path = Path(self.file("a.jsonl", records))
        path.write_text(path.read_text() + "not json\n")
        code, out, _ = run("data", "check", str(path), "--only", "records")
        self.assertEqual(code, 1)
        self.assertIn("E4 is not in the input", out)
        self.assertIn("line 13: not valid JSON", out)

    def test_json_prints_one_object(self):
        code, out, _ = run("data", "check", str(self.seed), "--json")
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc["problems"], 0)
        self.assertEqual(doc["records"], 12)
        self.assertEqual(doc["duplicates"]["groups"], 0)

    def test_setup_problems_exit_2(self):
        self.assertEqual(run("data", "check", str(self.dir / "nope.jsonl"))[0], 2)
        self.assertEqual(run("data", "check")[0], 2)
        code, _, err = run("data", "check", str(self.seed), "--only", "luck")
        self.assertEqual(code, 2)
        self.assertIn("luck", err)


class Dedupe(Base):
    def test_one_copy_of_each_is_kept_the_first(self):
        records = self.records + [recapture(self.records[2], "inc-1003.diagnose")]
        out_path = self.dir / "out" / "deduped.jsonl"
        code, out, _ = run("data", "dedupe", "--in", self.file("a.jsonl", records), "--out", str(out_path))
        self.assertEqual(code, 0)
        self.assertIn("read 13 records", out)
        self.assertIn("dropped 1 duplicate in 1 group", out)
        self.assertIn("inc-1003.diagnose is the same as inc-0003.diagnose", out)
        self.assertIn("kept 12 records", out)
        self.assertEqual([r["record_id"] for r in read(out_path)], [r["record_id"] for r in self.records])

    def test_nothing_to_drop_still_writes_the_file(self):
        out_path = self.dir / "deduped.jsonl"
        code, out, _ = run("data", "dedupe", "--in", str(self.seed), "--out", str(out_path))
        self.assertEqual(code, 0)
        self.assertIn("dropped 0 duplicates", out)
        self.assertEqual(len(read(out_path)), 12)

    def test_your_key_decides_what_a_duplicate_is(self):
        records = self.records + [recapture(self.records[2], "inc-1003.diagnose")]
        path = self.dir / "mine.py"
        path.write_text("def dedupe_key(record):\n    return record['record_id']\n")
        out_path = self.dir / "deduped.jsonl"
        code, out, _ = run("data", "dedupe", "--in", self.file("a.jsonl", records), "--out", str(out_path), "--impl", str(path))
        self.assertEqual(code, 0)
        self.assertEqual(len(read(out_path)), 13)


class Split(Base):
    def many(self):
        return [recapture(r, r["record_id"].replace("inc-00", "inc-20")) for r in self.records] + self.records

    def test_whole_blueprints_go_to_each_side_and_a_dataset_document_is_written(self):
        out_dir = self.dir / "v1"
        code, out, _ = run("data", "split", "--in", self.file("a.jsonl", self.many()), "--out-dir", str(out_dir))
        self.assertEqual(code, 0, out)
        self.assertIn("train: 18 records in 9 blueprints", out)
        self.assertIn("val: 6 records in 3 blueprints", out)
        self.assertIn("test: 0 records", out)
        train, val = read(out_dir / "train.jsonl"), read(out_dir / "val.jsonl")
        self.assertEqual(len(train) + len(val), 24)
        self.assertFalse({r["blueprint_id"] for r in train} & {r["blueprint_id"] for r in val})
        doc = json.loads((out_dir / "dataset.json").read_text())
        self.assertEqual(doc["counts"], {"train": 18, "val": 6, "test": 0})
        self.assertEqual(doc["blueprints"], {"train": 9, "val": 3})

    def test_the_kits_split_is_the_reference_split(self):
        records = self.many()
        out_dir = self.dir / "v1"
        run("data", "split", "--in", self.file("a.jsonl", records), "--out-dir", str(out_dir))
        expected = dataset.grouped_split(records, "blueprint_id", {"train": 0.75, "val": 0.25}, 453)
        self.assertEqual([r["record_id"] for r in read(out_dir / "val.jsonl")], [r["record_id"] for r in expected["val"]])

    def test_a_split_by_record_is_refused_and_nothing_is_written(self):
        path = self.dir / "mine.py"
        path.write_text("def grouped_split(records, group_key, fractions, seed):\n"
                        "    out = {n: [] for n in fractions}\n"
                        "    for i, r in enumerate(records):\n"
                        "        n = 'val' if i % 5 == 3 else 'train'\n"
                        "        out[n].append({**r, 'split': n})\n"
                        "    return out\n")
        out_dir = self.dir / "v1"
        code, out, _ = run("data", "split", "--in", self.file("a.jsonl", self.many()), "--out-dir", str(out_dir), "--impl", str(path))
        self.assertEqual(code, 1)
        self.assertIn("invalid: blueprint", out)
        self.assertIn("nothing was written", out)
        self.assertFalse(out_dir.exists())

    def test_the_test_set_is_not_built_here(self):
        code, _, err = run("data", "split", "--in", str(self.seed), "--out-dir", str(self.dir / "v"), "--fractions", "train=0.6,val=0.2,test=0.2")
        self.assertEqual(code, 2)
        self.assertIn("sealed", err)

    def test_fractions_must_add_up_to_one(self):
        code, _, err = run("data", "split", "--in", str(self.seed), "--out-dir", str(self.dir / "v"), "--fractions", "train=0.5,val=0.2")
        self.assertEqual(code, 2)
        self.assertIn("add up to 1", err)
        code, _, err = run("data", "split", "--in", str(self.seed), "--out-dir", str(self.dir / "v"), "--fractions", "train")
        self.assertEqual(code, 2)

    def test_a_function_that_returns_the_wrong_thing_is_a_setup_problem(self):
        path = self.dir / "mine.py"
        path.write_text("def grouped_split(records, group_key, fractions, seed):\n    return None\n")
        code, out, _ = run("data", "split", "--in", str(self.seed), "--out-dir", str(self.dir / "v"), "--impl", str(path))
        self.assertEqual(code, 1)
        self.assertIn("must be a dict", out)


class Negative(Base):
    def test_the_kits_ask_for_more_record(self):
        out_path = self.dir / "negative.jsonl"
        code, out, _ = run("data", "negative", "--bundle", "inc-0001", "--out", str(out_path))
        self.assertEqual(code, 0, out)
        self.assertIn("without E3, E4", out)
        self.assertIn("kept E1, E2", out)
        record = read(out_path)[0]
        self.assertEqual(record["record_id"], "inc-0001-ask.diagnose")

    def test_the_reference_diagnosis_is_refused_and_nothing_is_written(self):
        path = self.dir / "mine.py"
        path.write_text("def ask_for_more(bundle, kept, dropped):\n    return dict(bundle.reference['answer'])\n")
        out_path = self.dir / "negative.jsonl"
        code, out, _ = run("data", "negative", "--bundle", "inc-0001", "--out", str(out_path), "--impl", str(path))
        self.assertEqual(code, 1)
        self.assertIn("E3 is not in the input", out)
        self.assertIn("nothing was written", out)
        self.assertFalse(out_path.exists())

    def test_a_bundle_with_no_diagnosis_cannot_be_made_a_negative(self):
        code, _, err = run("data", "negative", "--bundle", "inc-0002", "--out", str(self.dir / "n.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("nothing decisive", err)

    def test_the_items_to_drop_can_be_named(self):
        out_path = self.dir / "negative.jsonl"
        code, out, _ = run("data", "negative", "--bundle", "inc-0001", "--drop", "E4", "--out", str(out_path))
        self.assertEqual(code, 0)
        self.assertIn("without E4", out)

    def test_json_prints_one_object(self):
        code, out, _ = run("data", "negative", "--bundle", "inc-0001", "--out", str(self.dir / "n.jsonl"), "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["record_id"], "inc-0001-ask.diagnose")


ROWS = [{"source_id": "seed-incidents", "use": "training", "name": "Twelve recorded incidents", "url": "shared/bundles/seed",
         "licence": "CC-BY-4.0", "attribution": "The school", "checked_on": "2026-12-27", "note": None}]


class Sources(Base):
    def test_a_good_register_is_listed(self):
        path = self.dir / "sources.json"
        path.write_text(json.dumps({"schema": "sources/1", "sources": ROWS}))
        code, out, _ = run("data", "sources", str(path))
        self.assertEqual(code, 0)
        self.assertIn("1 source", out)
        self.assertIn("seed-incidents  training  CC-BY-4.0", out)

    def test_a_blank_fact_is_named_and_exits_1(self):
        path = self.dir / "sources.json"
        path.write_text(json.dumps({"schema": "sources/1", "sources": [{**ROWS[0], "licence": ""}]}))
        code, out, _ = run("data", "sources", str(path))
        self.assertEqual(code, 1)
        self.assertIn("invalid: seed-incidents: licence must not be empty", out)

    def test_a_file_that_is_not_json_exits_2(self):
        path = self.dir / "sources.json"
        path.write_text("{")
        self.assertEqual(run("data", "sources", str(path))[0], 2)


class Card(Base):
    def prepare(self):
        out_dir = self.dir / "v1"
        records = [recapture(r, r["record_id"].replace("inc-00", "inc-20")) for r in self.records] + self.records
        run("data", "split", "--in", self.file("a.jsonl", records), "--out-dir", str(out_dir))
        sources = self.dir / "sources.json"
        sources.write_text(json.dumps({"schema": "sources/1", "sources": ROWS}))
        return str(out_dir / "dataset.json"), str(sources)

    def test_a_card_is_written_from_the_files_and_then_fails_its_check_until_it_is_finished(self):
        dataset_json, sources = self.prepare()
        card = self.dir / "report" / "dataset-card.md"
        code, out, _ = run("data", "card", "--dataset", dataset_json, "--sources", sources, "--out", str(card))
        self.assertEqual(code, 0, out)
        self.assertIn("- train: 18 records in 9 blueprints", card.read_text())
        code, out, _ = run("data", "card", "--check", str(card), "--dataset", dataset_json)
        self.assertEqual(code, 1)
        self.assertEqual(out.count("still says WRITE THIS"), 4)
        card.write_text(card.read_text().replace("WRITE THIS", "Written. This sentence says enough about the section"))
        code, out, _ = run("data", "card", "--check", str(card), "--dataset", dataset_json)
        self.assertEqual(code, 0, out)
        self.assertIn("the card is complete", out)

    def test_an_existing_card_is_not_overwritten_unless_forced(self):
        dataset_json, sources = self.prepare()
        card = self.dir / "dataset-card.md"
        card.write_text("my words")
        code, _, err = run("data", "card", "--dataset", dataset_json, "--sources", sources, "--out", str(card))
        self.assertEqual(code, 2)
        self.assertIn("--force", err)
        self.assertEqual(card.read_text(), "my words")
        self.assertEqual(run("data", "card", "--dataset", dataset_json, "--sources", sources, "--out", str(card), "--force")[0], 0)

    def test_a_register_with_problems_stops_the_card(self):
        dataset_json, sources = self.prepare()
        Path(sources).write_text(json.dumps({"schema": "sources/1", "sources": [{**ROWS[0], "licence": ""}]}))
        code, out, _ = run("data", "card", "--dataset", dataset_json, "--sources", sources, "--out", str(self.dir / "c.md"))
        self.assertEqual(code, 1)
        self.assertIn("licence must not be empty", out)

    def test_say_what_to_do(self):
        self.assertEqual(run("data", "card")[0], 2)


TOKENS = {"tokens": [{"id": 1, "piece": "a"}, {"id": 2, "piece": "b"}, {"id": 3, "piece": "c"}]}
RUNNING = {"running": True, "pid": 1, "url": "", "key": "base", "ctx": 8192, "model_gb": 1.0, "rss_gb": 1.0}


class Lengths(Base):
    def test_every_record_gets_its_lengths_and_the_report_names_the_longest(self):
        out_path = self.dir / "lengths.jsonl"
        with FakeServer({("POST", "/tokenize"): (200, TOKENS)}) as srv:
            with mock.patch("ftkit.cli.server.status", return_value={**RUNNING, "url": srv.url}):
                code, out, _ = run("data", "lengths", str(self.seed), "--write", str(out_path), "--limit", "5")
        self.assertEqual(code, 0, out)
        rows = read(out_path)
        self.assertEqual(len(rows), 12)
        self.assertEqual({(r["meta"]["tokens_in"], r["meta"]["tokens_out"]) for r in rows}, {(6, 3)})
        self.assertIn("12 records", out)
        self.assertIn("limit: 5 input tokens; 12 records are over it", out)

    def test_no_server_is_a_setup_problem(self):
        with mock.patch("ftkit.cli.server.status", return_value={"running": False}):
            code, _, err = run("data", "lengths", str(self.seed))
        self.assertEqual(code, 2)
        self.assertIn("ft serve", err)


class Reword(Base):
    def reply(self, content):
        return {("POST", "/v1/chat/completions"): (200, {"choices": [{"message": {"content": content}}]})}

    def test_the_model_rewords_and_the_file_records_both_versions(self):
        out_path = self.dir / "reworded.json"
        content = json.dumps({"unknowns": [], "next_check": "Check the names on the tracking-api Deployment: kubectl -n quayside get deployment tracking-api -o yaml"})
        with FakeServer(self.reply(content)) as srv:
            with mock.patch("ftkit.cli.server.status", return_value={**RUNNING, "url": srv.url}):
                code, out, _ = run("data", "reword", "--bundle", "inc-0001", "--out", str(out_path))
        self.assertEqual(code, 0, out)
        doc = json.loads(out_path.read_text())
        self.assertEqual(doc["schema"], "reworded/1")
        self.assertEqual(doc["original"]["next_check"][:7], "Compare")
        self.assertEqual(doc["reworded"]["next_check"][:5], "Check")
        code, out, _ = run("data", "reword-check", str(out_path), "--bundle", "inc-0001")
        self.assertEqual(code, 0, out)
        self.assertIn("ok", out)

    def test_an_invented_name_is_found(self):
        out_path = self.dir / "reworded.json"
        content = json.dumps({"unknowns": [], "next_check": "Set TRACKING_URL_V2 in E7"})
        with FakeServer(self.reply(content)) as srv:
            with mock.patch("ftkit.cli.server.status", return_value={**RUNNING, "url": srv.url}):
                run("data", "reword", "--bundle", "inc-0001", "--out", str(out_path))
        code, out, _ = run("data", "reword-check", str(out_path), "--bundle", "inc-0001")
        self.assertEqual(code, 1)
        self.assertIn("TRACKING_URL_V2", out)
        self.assertIn("E7", out)

    def test_a_reply_that_is_not_json_is_a_setup_problem(self):
        with FakeServer(self.reply("Sure, here it is")) as srv:
            with mock.patch("ftkit.cli.server.status", return_value={**RUNNING, "url": srv.url}):
                code, _, err = run("data", "reword", "--bundle", "inc-0001", "--out", str(self.dir / "r.json"))
        self.assertEqual(code, 2)
        self.assertIn("not JSON", err)


class Make(unittest.TestCase):
    def test_data_is_a_make_target_that_builds_and_checks(self):
        text = (LABS / "Makefile").read_text()
        self.assertRegex(text, r"(?m)^data:")
        self.assertIn("ft data build", text)
        self.assertIn("ft data check", text)


if __name__ == "__main__":
    unittest.main()
