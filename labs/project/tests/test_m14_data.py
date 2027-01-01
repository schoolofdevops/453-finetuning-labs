"""Module 14: `ft data count`, `ft data sample` and the one-split-per-file check of `ft data check`."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ftkit import cli  # noqa: E402
from ftkit.core import analysis  # noqa: E402

CODES = analysis.cause_codes()
WC, ENV, TN = "config.wrong-command", "config.missing-env-var", "image.tag-not-found"


def ft(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def record(n, verdict, cause=None, *, split="train", kind="diagnose", answer=None):
    body = answer if answer is not None else {"schema": "answer/1", "verdict": verdict, "cause_code": cause}
    return {"schema": "record/1", "record_id": f"inc-{n}.{kind}", "bundle_id": f"inc-{n}", "blueprint_id": f"bp-{n}", "split": split,
            "kind": kind, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                                       {"role": "assistant", "content": body if isinstance(body, str) else json.dumps(body)}],
            "meta": {}}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, records):
        path = self.dir / name
        path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records))
        return str(path)


class Count(Base):
    def sample(self):
        return self.write("train.jsonl", [record(1, "diagnosed", ENV), record(2, "diagnosed", ENV), record(3, "diagnosed", TN),
                                          record(4, "healthy"), record(5, "insufficient-evidence"), record(6, "healthy")])

    def test_one_row_per_label_in_taxonomy_order_with_zero_rows(self):
        code, out, err = ft("data", "count", self.sample())
        self.assertEqual((code, err), (0, ""))
        labels = [l.split()[0] for l in out.splitlines() if re.match(r"\s+\S+\s+\d+$", l)]
        self.assertEqual(labels, CODES + ["healthy", "insufficient-evidence"])

    def test_a_cause_code_with_no_record_shows_a_zero(self):
        _, out, _ = ft("data", "count", self.sample())
        self.assertRegex(out, r"config\.wrong-command\s+0\n")
        self.assertRegex(out, r"config\.missing-env-var\s+2\n")
        self.assertRegex(out, r"healthy\s+2\n")
        self.assertRegex(out, r"insufficient-evidence\s+1\n")

    def test_it_ends_with_the_codes_that_have_no_record(self):
        _, out, _ = ft("data", "count", self.sample())
        last = out.strip().splitlines()[-1]
        self.assertTrue(last.startswith("no record for"), last)
        self.assertIn(WC, last)
        self.assertNotIn(ENV, last)
        self.assertNotIn(TN, last)

    def test_every_code_present(self):
        records = [record(i, "diagnosed", c) for i, c in enumerate(CODES)]
        _, out, _ = ft("data", "count", self.write("all.jsonl", records))
        self.assertEqual(out.strip().splitlines()[-1], "every cause code has at least one record")

    def test_a_code_outside_the_list_gets_its_own_row(self):
        _, out, _ = ft("data", "count", self.write("x.jsonl", [record(1, "diagnosed", "config.made-up")]))
        self.assertRegex(out, r"config\.made-up \(not in the list\)\s+1\n")

    def test_other_kinds_and_unreadable_answers_are_named_not_counted(self):
        path = self.write("m.jsonl", [record(1, "healthy"), record(2, "x", kind="classify", answer={"family": "config"}),
                                      record(3, "x", answer="not json at all")])
        _, out, _ = ft("data", "count", path)
        self.assertIn("1 record of another kind", out)
        self.assertIn("1 record whose answer could not be read", out)
        self.assertRegex(out, r"healthy\s+1\n")

    def test_the_file_name_and_record_count_head_each_table(self):
        a, b = self.sample(), self.write("val.jsonl", [record(9, "healthy", split="val")])
        _, out, _ = ft("data", "count", a, b)
        self.assertIn(f"{a}: 6 records", out)
        self.assertIn(f"{b}: 1 record", out)
        self.assertEqual(out.count("every cause code") + out.count("no record for"), 2)

    def test_missing_file_is_2(self):
        code, out, err = ft("data", "count", str(self.dir / "nope.jsonl"))
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error: "))

    def test_no_file_is_2(self):
        code, _, err = ft("data", "count")
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_the_real_training_file_shows_a_zero(self):
        real = Path(__file__).resolve().parents[2] / "m13" / "work" / "data" / "train.jsonl"
        if not real.is_file():
            self.skipTest("m13/work/data/train.jsonl is not here")
        code, out, _ = ft("data", "count", str(real))
        self.assertEqual(code, 0)
        self.assertRegex(out, r"healthy\s+\d+")


class Sample(Base):
    def many(self):
        rows = [record(i, "diagnosed", ENV) for i in range(10)] + [record(100 + i, "diagnosed", TN) for i in range(4)] \
            + [record(200, "healthy")] + [record(300 + i, "insufficient-evidence") for i in range(3)]
        return self.write("in.jsonl", rows), rows

    def run_sample(self, fraction="0.5", seed="7", name="out.jsonl", src=None):
        src = src or self.many()[0]
        out = str(self.dir / name)
        code, text, err = ft("data", "sample", src, "--fraction", fraction, "--seed", seed, "--out", out)
        return code, text, err, out

    def read(self, path):
        return [json.loads(l) for l in Path(path).read_text().splitlines()]

    def test_each_label_keeps_its_rounded_share_and_at_least_one(self):
        code, text, err, out = self.run_sample("0.5")
        self.assertEqual((code, err), (0, ""))
        labels = [analysis.reference_label(r) for r in self.read(out)]
        self.assertEqual({k: labels.count(k) for k in set(labels)}, {ENV: 5, TN: 2, "healthy": 1, "insufficient-evidence": 2})

    def test_a_tiny_fraction_still_keeps_one_record_of_each_label(self):
        _, _, _, out = self.run_sample("0.01")
        self.assertEqual(sorted(analysis.reference_label(r) for r in self.read(out)), sorted([ENV, TN, "healthy", "insufficient-evidence"]))

    def test_fraction_1_keeps_every_record_in_the_same_order(self):
        src, rows = self.many()
        _, _, _, out = self.run_sample("1", src=src)
        self.assertEqual(self.read(out), rows)

    def test_the_subset_is_in_the_original_file_order(self):
        src, rows = self.many()
        _, _, _, out = self.run_sample("0.5", src=src)
        ids = [r["record_id"] for r in self.read(out)]
        self.assertEqual(ids, [r["record_id"] for r in rows if r["record_id"] in set(ids)])

    def test_the_same_seed_gives_the_same_file_and_another_seed_a_different_one(self):
        src = self.many()[0]
        _, _, _, a = self.run_sample("0.5", "1", "a.jsonl", src)
        _, _, _, b = self.run_sample("0.5", "1", "b.jsonl", src)
        _, _, _, c = self.run_sample("0.5", "2", "c.jsonl", src)
        self.assertEqual(Path(a).read_text(), Path(b).read_text())
        self.assertNotEqual(Path(a).read_text(), Path(c).read_text())

    def test_it_prints_the_counts_before_and_after(self):
        _, text, _, out = self.run_sample("0.5")
        self.assertRegex(text, r"config\.missing-env-var\s+10\s+5")
        self.assertRegex(text, r"image\.tag-not-found\s+4\s+2")
        self.assertIn("18 -> 10", text)
        self.assertIn(f"wrote {out}", text)

    def test_a_fraction_outside_0_to_1_is_2(self):
        src = self.many()[0]
        for bad in ("0", "-0.5", "1.5", "abc"):
            code, text, err, out = self.run_sample(bad, src=src)
            self.assertEqual((code, text), (2, ""), bad)
            self.assertTrue(err.startswith("error: "), bad)
            self.assertFalse(Path(out).exists(), bad)

    def test_it_does_not_overwrite_its_input(self):
        src = self.many()[0]
        code, _, err = ft("data", "sample", src, "--fraction", "0.5", "--seed", "1", "--out", src)
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_a_missing_file_is_2(self):
        code, _, err = ft("data", "sample", str(self.dir / "no.jsonl"), "--fraction", "0.5", "--seed", "1", "--out", str(self.dir / "o.jsonl"))
        self.assertEqual(code, 2)

    def test_the_seed_defaults_to_the_pinned_one(self):
        src = self.many()[0]
        code, _, _ = ft("data", "sample", src, "--fraction", "0.5", "--out", str(self.dir / "d.jsonl"))
        self.assertEqual(code, 0)


class OneSplitPerFile(Base):
    def check(self, *files):
        return ft("data", "check", "--only", "one-split", *files)

    def test_a_clean_file_passes(self):
        code, out, _ = self.check(self.write("t.jsonl", [record(1, "healthy"), record(2, "healthy")]))
        self.assertEqual(code, 0)
        self.assertIn("one split per file: no file holds more than one split", out)

    def test_a_mixed_file_is_a_problem_that_names_everything(self):
        rows = [record(i, "healthy") for i in range(1, 6)] + [record(90, "healthy", split="val"), record(91, "healthy", split="val")]
        path = self.write("train.jsonl", rows)
        code, out, _ = self.check(path)
        self.assertEqual(code, 1)
        self.assertIn("one split per file: 1 file holds records of more than one split", out)
        self.assertIn(path, out)
        self.assertIn("train 5", out)
        self.assertIn("val 2", out)
        self.assertIn("inc-90.diagnose", out)
        self.assertIn("inc-91.diagnose", out)
        self.assertIn("validation or test records must never be trained on", out.lower())
        self.assertIn("1 problem", out)

    def test_only_the_first_few_ids_of_the_minority_are_listed(self):
        rows = [record(i, "healthy") for i in range(1, 30)] + [record(100 + i, "healthy", split="val") for i in range(12)]
        _, out, _ = self.check(self.write("t.jsonl", rows))
        self.assertIn("inc-100.diagnose", out)
        self.assertNotIn("inc-111.diagnose", out)
        self.assertIn("and 7 more", out)

    def test_two_files_that_each_hold_one_split_pass(self):
        a = self.write("a.jsonl", [record(1, "healthy")])
        b = self.write("b.jsonl", [record(2, "healthy", split="val")])
        self.assertEqual(self.check(a, b)[0], 0)

    def test_json_has_the_new_key(self):
        path = self.write("t.jsonl", [record(1, "healthy"), record(2, "healthy", split="val")])
        code, out, _ = ft("data", "check", "--only", "one-split", "--json", path)
        doc = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(doc["one_split"]["files"][0]["splits"], {"train": 1, "val": 1})

    def test_it_runs_with_the_other_checks_by_default(self):
        path = self.write("t.jsonl", [record(1, "healthy"), record(2, "healthy", split="val")])
        _, out, _ = ft("data", "check", path)
        self.assertIn("one split per file:", out)


if __name__ == "__main__":
    unittest.main()
