"""Tests for the schema added in module 9: my-baseline/1 (the learner's sketch of their cheapest credible baseline)."""
import unittest

from ftkit.core.schema import load_schema, validate

GOOD = {"schema": "my-baseline/1", "task": "Sort support tickets by urgency",
        "baseline": "A plain prompt with the output contract and two worked tickets",
        "cost_to_try": "Half a day of an engineer, no new tools",
        "credible_because": "It is what a colleague would try before asking for a training budget",
        "number_to_beat": "The share of tickets sorted correctly by last month's manual triage",
        "what_it_would_miss": "Tickets that need the customer's plan, which the prompt cannot see",
        "decision_owner": "The support team lead"}


def problems(value):
    schema = load_schema("my-baseline/1")
    assert schema is not None, "there is no schema file for my-baseline/1"
    return validate(value, schema)


class MyBaseline(unittest.TestCase):
    def test_a_complete_sketch_is_valid(self):
        self.assertEqual(problems(GOOD), [])

    def test_empty_text_is_not_a_sketch(self):
        bad = {**GOOD, "baseline": "", "number_to_beat": ""}
        self.assertEqual(len(problems(bad)), 2)

    def test_a_missing_field_is_named(self):
        bad = dict(GOOD)
        del bad["cost_to_try"]
        self.assertIn("cost_to_try", " ".join(problems(bad)))

    def test_an_unknown_field_is_refused(self):
        self.assertEqual(len(problems({**GOOD, "extra": "x"})), 1)


if __name__ == "__main__":
    unittest.main()
