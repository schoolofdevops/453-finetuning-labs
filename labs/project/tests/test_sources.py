"""Tests for ftkit.core.sources: the source register and the dataset card."""
import copy
import unittest

from ftkit.core import sources

ROW = {"source_id": "seed-incidents", "use": "training", "name": "Twelve recorded incidents", "url": "shared/bundles/seed",
       "licence": "CC-BY-4.0", "attribution": "The school", "checked_on": "2026-12-27", "note": None}
DOC = {"schema": "sources/1", "sources": [ROW]}
DATASET = {"schema": "dataset/1", "dataset": "practice", "task": "k8s-rca", "counts": {"train": 18, "val": 7, "test": 0},
           "sha256": {"train": "a" * 64, "val": "b" * 64}, "built_from": "records-flawed.jsonl", "blueprints": {"train": 9, "val": 3}}


def with_row(**changes):
    return {"schema": "sources/1", "sources": [{**ROW, **changes}]}


class Register(unittest.TestCase):
    def test_a_good_register_has_no_problems(self):
        self.assertEqual(sources.register_problems(DOC), [])

    def test_a_blank_fact_is_named_by_source_and_field(self):
        problems = sources.register_problems(with_row(licence="", checked_on=""))
        self.assertEqual(len(problems), 2)
        self.assertTrue(all(p.startswith("seed-incidents: ") for p in problems))
        self.assertTrue(any("licence" in p for p in problems))
        self.assertTrue(any("checked_on" in p for p in problems))

    def test_a_training_source_needs_a_known_licence(self):
        problems = sources.register_problems(with_row(licence="unknown"))
        self.assertEqual(len(problems), 1)
        self.assertIn("training", problems[0])

    def test_an_excluded_source_says_why(self):
        self.assertEqual(sources.register_problems(with_row(use="excluded", licence="unknown", note="Licence not stated")), [])
        problems = sources.register_problems(with_row(use="excluded", note=None))
        self.assertEqual(len(problems), 1)
        self.assertIn("excluded", problems[0])

    def test_a_licence_that_asks_for_credit_needs_an_attribution(self):
        problems = sources.register_problems(with_row(attribution=None))
        self.assertEqual(len(problems), 1)
        self.assertIn("attribution", problems[0])
        self.assertEqual(sources.register_problems(with_row(licence="Apache-2.0", attribution=None)), [])

    def test_two_rows_cannot_share_an_id(self):
        doc = {"schema": "sources/1", "sources": [ROW, copy.deepcopy(ROW)]}
        problems = sources.register_problems(doc)
        self.assertEqual(len(problems), 1)
        self.assertIn("twice", problems[0])

    def test_a_register_that_is_not_an_object_is_one_problem(self):
        self.assertEqual(len(sources.register_problems([])), 1)

    def test_the_summary_lists_one_line_per_source(self):
        self.assertEqual(sources.register_lines(DOC), ["seed-incidents  training  CC-BY-4.0  Twelve recorded incidents"])


class Card(unittest.TestCase):
    def test_the_skeleton_holds_the_facts_and_four_sections_to_write(self):
        text = sources.card_skeleton(DATASET, DOC)
        for heading in ("# Dataset card: practice", "## Contents", "## Sources", "## What it is for",
                        "## What it must not be used for", "## Known limits", "## Owner and licence terms"):
            self.assertIn(heading, text)
        self.assertIn("- train: 18 records in 9 blueprints", text)
        self.assertIn("- val: 7 records in 3 blueprints", text)
        self.assertIn("- test: 0 records", text)
        self.assertIn("seed-incidents (training): CC-BY-4.0", text)
        self.assertEqual(text.count("WRITE THIS"), 4)

    def test_the_untouched_skeleton_fails_its_check_naming_each_section(self):
        problems = sources.card_problems(sources.card_skeleton(DATASET, DOC), DATASET)
        self.assertEqual(len(problems), 4)
        self.assertTrue(any("What it is for" in p for p in problems))
        self.assertTrue(any("Owner and licence terms" in p for p in problems))

    def written(self):
        text = sources.card_skeleton(DATASET, DOC)
        sentences = ["It is a practice set for learning to clean and split data.", "It must not be used to train a model for release.",
                     "Twelve recordings stand behind it, so scores on it mean little.", "The school owns it under CC-BY-4.0; credit the school."]
        out = []
        for line in text.splitlines():
            out.append(sentences.pop(0) if line.startswith("WRITE THIS") else line)
        return "\n".join(out)

    def test_a_written_card_passes(self):
        self.assertEqual(sources.card_problems(self.written(), DATASET), [])

    def test_a_missing_heading_is_named(self):
        text = self.written().replace("## Known limits", "## Notes")
        problems = sources.card_problems(text, DATASET)
        self.assertEqual(len(problems), 1)
        self.assertIn("Known limits", problems[0])

    def test_a_section_with_a_few_words_is_not_written(self):
        text = self.written().replace("It must not be used to train a model for release.", "No.")
        problems = sources.card_problems(text, DATASET)
        self.assertEqual(len(problems), 1)
        self.assertIn("What it must not be used for", problems[0])

    def test_a_count_that_disagrees_with_the_dataset_is_named(self):
        text = self.written().replace("- train: 18 records", "- train: 19 records")
        problems = sources.card_problems(text, DATASET)
        self.assertEqual(len(problems), 1)
        self.assertIn("train", problems[0])
        self.assertIn("18", problems[0])


if __name__ == "__main__":
    unittest.main()
