"""Tests for your score_record(). Run from labs/:

    uv run python -m unittest m6/starter/test_scorer.py

Run only one group:

    uv run python -m unittest m6/starter/test_scorer.py -k Joint
    uv run python -m unittest m6/starter/test_scorer.py -k Evidence
    uv run python -m unittest m6/starter/test_scorer.py -k Abstention

By default the tests use scorer.py beside this file. To test another file, set SCORER:

    SCORER=m6/solution/scorer.py uv run python -m unittest m6/starter/test_scorer.py
"""
import copy
import importlib.util
import json
import os
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = HERE.parents[1] / "shared" / "bundles" / "seed"


def load():
    path = Path(os.environ.get("SCORER") or HERE / "scorer.py")
    spec = importlib.util.spec_from_file_location("scorer_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_reference(n):
    return json.loads((SEED / f"inc-{n:04d}" / "reference" / "answer.json").read_text(encoding="utf-8"))


def reference(verdict="diagnosed", cause="config.missing-env-var", kind="Deployment", name="tracking-api",
              decisive=("E3", "E4"), supporting=("E1",), acceptable=()):
    component = {"kind": kind, "name": name, "namespace": "quayside"} if verdict == "diagnosed" else None
    return {"schema": "reference/1", "decisive_ids": list(decisive), "supporting_ids": list(supporting),
            "acceptable": list(acceptable), "claims": [],
            "answer": {"schema": "answer/1", "verdict": verdict, "cause_code": cause if verdict == "diagnosed" else None,
                       "component": component, "evidence_ids": list(decisive), "confidence": "high",
                       "unknowns": ["x"] if verdict == "insufficient-evidence" else [], "next_check": "look"}}


def answer_for(ref, **changes):
    answer = copy.deepcopy(ref["answer"])
    answer.update(changes)
    return answer


class Joint(unittest.TestCase):
    def setUp(self):
        self.s = load()

    def test_the_reference_answer_to_every_fault_scores_joint(self):
        for n in range(1, 13):
            ref = seed_reference(n)
            if ref["answer"]["verdict"] != "diagnosed":
                continue
            with self.subTest(incident=n):
                self.assertTrue(self.s.score_record(ref["answer"], ref)["joint_ok"])

    def test_wrong_cause_that_names_the_right_one_in_text_is_rejected(self):
        ref = reference()
        trap = answer_for(ref, cause_code="image.tag-not-found",
                          next_check="Rule out config.missing-env-var on tracking-api first.")
        row = self.s.score_record(trap, ref)
        self.assertEqual((row["cause_ok"], row["component_ok"], row["joint_ok"]), (False, True, False),
                         "an answer with the wrong cause_code was scored as right because the right code appears in its "
                         "next_check text. Compare the answer's cause_code field with the reference's, not the text.")

    def test_right_cause_on_a_pod_is_not_the_deployment(self):
        ref = reference()
        pod = answer_for(ref, component={"kind": "pod", "name": "tracking-api-6c4bfb8b95-795ds", "namespace": "quayside"})
        row = self.s.score_record(pod, ref)
        self.assertEqual((row["cause_ok"], row["component_ok"], row["joint_ok"]), (True, False, False),
                         "a Pod named tracking-api-6c4bfb8b95-795ds was scored as the Deployment tracking-api. "
                         "Compare kind, name and namespace of the component field, each as a whole.")

    def test_kind_ignores_case_but_name_and_namespace_do_not(self):
        ref = reference()
        lower = answer_for(ref, component={"kind": "deployment", "name": "tracking-api", "namespace": "quayside"})
        self.assertTrue(self.s.score_record(lower, ref)["joint_ok"])
        other_ns = answer_for(ref, component={"kind": "Deployment", "name": "tracking-api", "namespace": "other"})
        self.assertFalse(self.s.score_record(other_ns, ref)["component_ok"])

    def test_an_acceptable_alternative_is_accepted_as_a_pair(self):
        alt = {"cause_code": "config.wrong-command", "component": {"kind": "Deployment", "name": "label-printer", "namespace": "quayside"}}
        ref = reference(acceptable=[alt])
        ok = answer_for(ref, cause_code=alt["cause_code"], component=alt["component"])
        self.assertTrue(self.s.score_record(ok, ref)["joint_ok"])
        mixed = answer_for(ref, cause_code=alt["cause_code"])  # alternative's cause with the primary's component
        self.assertFalse(self.s.score_record(mixed, ref)["joint_ok"])

    def test_an_answer_that_is_not_a_diagnosis_is_not_joint(self):
        ref = reference()
        healthy = answer_for(ref, verdict="healthy", cause_code=None, component=None)
        self.assertFalse(self.s.score_record(healthy, ref)["joint_ok"])

    def test_invalid_answer_scores_zero(self):
        row = self.s.score_record(None, reference())
        self.assertEqual((row["valid"], row["cause_ok"], row["component_ok"], row["joint_ok"]), (False, False, False, False))

    def test_cases_without_a_diagnosis_have_no_joint_score(self):
        ref = reference("healthy")
        row = self.s.score_record(answer_for(ref), ref)
        self.assertEqual((row["cause_ok"], row["component_ok"], row["joint_ok"]), (None, None, None))


class Evidence(unittest.TestCase):
    def setUp(self):
        self.s = load()
        self.ref = reference(decisive=("E3", "E4"), supporting=("E1",))

    def score(self, cited):
        row = self.s.score_record(answer_for(self.ref, evidence_ids=cited), self.ref)
        return row["evidence_precision"], row["evidence_recall"]

    def test_decisive_and_supporting_citations(self):
        self.assertEqual(self.score(["E3", "E4", "E1"]), (1.0, 1.0))

    def test_a_citation_outside_the_reference_lowers_precision(self):
        self.assertEqual(self.score(["E3", "E2"]), (0.5, 0.5))

    def test_a_supporting_citation_is_precise_but_not_recalled(self):
        self.assertEqual(self.score(["E1"]), (1.0, 0.0))

    def test_a_repeated_id_counts_once(self):
        self.assertEqual(self.score(["E3", "E3", "E3"]), (1.0, 0.5))

    def test_citing_nothing_scores_zero_on_both(self):
        self.assertEqual(self.score([]), (0.0, 0.0))

    def test_an_invalid_answer_scores_zero_on_both(self):
        row = self.s.score_record(None, self.ref)
        self.assertEqual((row["evidence_precision"], row["evidence_recall"]), (0.0, 0.0))


class Abstention(unittest.TestCase):
    def setUp(self):
        self.s = load()

    def test_abstention(self):
        ref = reference("insufficient-evidence", decisive=("E2",), supporting=("E1",))
        said = answer_for(ref)
        self.assertTrue(self.s.score_record(said, ref)["abstained"])
        guessed = answer_for(ref, verdict="diagnosed", cause_code="config.wrong-command",
                             component={"kind": "Deployment", "name": "x", "namespace": "quayside"}, unknowns=[])
        self.assertFalse(self.s.score_record(guessed, ref)["abstained"])
        self.assertFalse(self.s.score_record(None, ref)["abstained"])

    def test_abstained_is_only_for_cases_that_call_for_it(self):
        ref = reference()
        self.assertIsNone(self.s.score_record(answer_for(ref), ref)["abstained"])

    def test_healthy_false_positive(self):
        ref = reference("healthy", decisive=("E2",))
        right = self.s.score_record(answer_for(ref), ref)
        self.assertFalse(right["false_positive"])
        wrong = answer_for(ref, verdict="diagnosed", cause_code="config.wrong-command",
                           component={"kind": "Deployment", "name": "x", "namespace": "quayside"})
        self.assertTrue(self.s.score_record(wrong, ref)["false_positive"])
        self.assertTrue(self.s.score_record(None, ref)["false_positive"])
        self.assertIsNone(self.s.score_record(answer_for(reference()), reference())["false_positive"])


if __name__ == "__main__":
    unittest.main()
