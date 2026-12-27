"""Tests for tasks/k8s-rca/scorer.py: score_record() and aggregate()."""
import copy
import importlib.util
import json
import unittest
from pathlib import Path

LABS = Path(__file__).resolve().parents[2]
SEED = LABS / "shared" / "bundles" / "seed"
SCORER = LABS / "project" / "tasks" / "k8s-rca" / "scorer.py"


def load():
    spec = importlib.util.spec_from_file_location("k8s_rca_scorer", SCORER)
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
        self.assertEqual((row["cause_ok"], row["component_ok"], row["joint_ok"]), (False, True, False))

    def test_right_cause_on_a_pod_is_not_the_deployment(self):
        ref = reference()
        pod = answer_for(ref, component={"kind": "pod", "name": "tracking-api-6c4bfb8b95-795ds", "namespace": "quayside"})
        row = self.s.score_record(pod, ref)
        self.assertEqual((row["cause_ok"], row["component_ok"], row["joint_ok"]), (True, False, False))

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


class Bookkeeping(unittest.TestCase):
    def setUp(self):
        self.s = load()

    def test_every_field_is_returned(self):
        ref = reference()
        self.assertEqual(set(self.s.score_record(answer_for(ref), ref)), set(self.s.FIELDS))

    def test_correct_and_overconfident(self):
        ref = reference()
        wrong = answer_for(ref, cause_code="image.tag-not-found", confidence="high")
        row = self.s.score_record(wrong, ref)
        self.assertEqual((row["correct"], row["confident"]), (False, True))
        modest = self.s.score_record(answer_for(ref, cause_code="image.tag-not-found", confidence="low"), ref)
        self.assertEqual((modest["correct"], modest["confident"]), (False, False))
        self.assertTrue(self.s.score_record(answer_for(ref), ref)["correct"])

    def test_labels_are_the_family_or_the_verdict(self):
        ref = reference()
        row = self.s.score_record(answer_for(ref, cause_code="image.tag-not-found"), ref)
        self.assertEqual((row["label"], row["predicted"]), ("config", "image"))
        self.assertEqual(self.s.score_record(None, ref)["predicted"], None)
        healthy = reference("healthy", decisive=("E2",))
        row = self.s.score_record(answer_for(healthy), healthy)
        self.assertEqual((row["label"], row["predicted"]), ("healthy", "healthy"))


def row(**changes):
    base = {"valid": True, "expected": "diagnosed", "verdict": "diagnosed", "cause_ok": True, "component_ok": True,
            "joint_ok": True, "evidence_precision": 1.0, "evidence_recall": 1.0, "abstained": None,
            "false_positive": None, "correct": True, "confident": False, "label": "config", "predicted": "config"}
    base.update(changes)
    return base


class Aggregate(unittest.TestCase):
    def setUp(self):
        self.s = load()

    def metrics(self, rows):
        return self.s.aggregate(rows)["metrics"]

    def test_accuracy_is_over_fault_cases_only(self):
        rows = [row(), row(joint_ok=False, cause_ok=False, correct=False),
                row(expected="healthy", joint_ok=None, cause_ok=None, component_ok=None, label="healthy", predicted="healthy")]
        m = self.metrics(rows)
        self.assertEqual((m["joint_accuracy"], m["cause_accuracy"], m["component_accuracy"]), (0.5, 0.5, 1.0))

    def test_a_metric_with_nothing_to_measure_is_null(self):
        m = self.metrics([row()])
        self.assertIsNone(m["abstention_rate"])
        self.assertIsNone(m["healthy_false_positive_rate"])
        self.assertIsNone(m["overconfidence_rate"])

    def test_abstention_false_positive_valid_and_overconfidence(self):
        rows = [row(expected="insufficient-evidence", abstained=True, joint_ok=None, cause_ok=None, component_ok=None, label="insufficient-evidence", predicted="insufficient-evidence"),
                row(expected="insufficient-evidence", abstained=False, joint_ok=None, cause_ok=None, component_ok=None, correct=False, confident=True, label="insufficient-evidence", predicted="config"),
                row(expected="healthy", false_positive=True, joint_ok=None, cause_ok=None, component_ok=None, correct=False, confident=False, label="healthy", predicted="config"),
                row(valid=False, joint_ok=False, correct=False, evidence_precision=0.0, evidence_recall=0.0, predicted=None)]
        m = self.metrics(rows)
        self.assertEqual(m["abstention_rate"], 0.5)
        self.assertEqual(m["healthy_false_positive_rate"], 1.0)
        self.assertEqual(m["valid_rate"], 0.75)
        self.assertAlmostEqual(m["overconfidence_rate"], 1 / 3)
        self.assertEqual(m["evidence_precision"], 0.75)

    def test_macro_f1_gives_each_label_equal_weight(self):
        rows = [row(label="a", predicted="a"), row(label="a", predicted="a"), row(label="a", predicted="a"),
                row(label="b", predicted="a")]
        # label a: precision 3/4, recall 1, F1 6/7; label b: recall 0, F1 0
        self.assertAlmostEqual(self.metrics(rows)["macro_f1"], (6 / 7 + 0) / 2)

    def test_an_invalid_answer_is_a_wrong_prediction_for_its_label_only(self):
        rows = [row(label="a", predicted="a"), row(label="b", predicted=None, valid=False)]
        self.assertAlmostEqual(self.metrics(rows)["macro_f1"], 0.5)

    def test_by_family_and_counts(self):
        rows = [row(label="config"), row(label="config", joint_ok=False), row(label="image", predicted="image"),
                row(expected="healthy", label="healthy", predicted="healthy", joint_ok=None, cause_ok=None, component_ok=None)]
        out = self.s.aggregate(rows)
        self.assertEqual(out["by_family"], {"config": {"n": 2, "joint_accuracy": 0.5}, "image": {"n": 1, "joint_accuracy": 1.0}})
        self.assertEqual(out["counts"]["joint_accuracy"], [2, 3])

    def test_no_rows_measure_nothing(self):
        out = self.s.aggregate([])
        self.assertTrue(all(v is None for v in out["metrics"].values()))


if __name__ == "__main__":
    unittest.main()
