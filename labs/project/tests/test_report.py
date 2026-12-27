"""Tests for ftkit.core.report: the by-family table over score files (module 9)."""
import unittest

from ftkit.core import KitError
from ftkit.core import report


def doc(system, fam, counts):
    return {"schema": "scores/1", "system": system, "split": "val", "n": 30, "by_family": fam, "counts": counts,
            "metrics": {"valid_rate": 0.5}}


B0 = doc("B0", {"config": {"n": 3, "joint_accuracy": 0.0}, "image": {"n": 3, "joint_accuracy": 0.0}},
         {"joint_accuracy": [0, 6], "abstention_rate": [0, 3], "healthy_false_positive_rate": [0, 3], "valid_rate": [0, 30]})
B1 = doc("B1", {"config": {"n": 3, "joint_accuracy": 1.0}, "image": {"n": 3, "joint_accuracy": 2 / 3},
                "storage": {"n": 3, "joint_accuracy": 0.0}},
         {"joint_accuracy": [5, 9], "abstention_rate": [2, 3], "healthy_false_positive_rate": [1, 3], "valid_rate": [28, 30]})


class Families(unittest.TestCase):
    def test_one_row_per_family_with_counts_for_each_system(self):
        lines = report.families_table([B0, B1]).splitlines()
        header = lines[0].split()
        self.assertEqual(header, ["fault", "family", "B0", "B1"])
        row = {l.split()[0]: l.split()[1:] for l in lines[1:] if l.split() and l.split()[0] in {"config", "image", "storage"}}
        self.assertEqual(row["config"], ["0", "of", "3", "3", "of", "3"])
        self.assertEqual(row["image"], ["0", "of", "3", "2", "of", "3"])

    def test_a_family_one_system_never_saw_is_marked_not_run(self):
        text = report.families_table([B0, B1])
        self.assertIn("storage", text)
        self.assertRegex([l for l in text.splitlines() if l.startswith("storage")][0], r"-\s+0 of 3")

    def test_totals_and_the_two_other_case_types_are_shown(self):
        text = report.families_table([B0, B1])
        self.assertRegex(text, r"all faults\s+0 of 6\s+5 of 9")
        self.assertRegex(text, r"insufficient evidence, said so\s+0 of 3\s+2 of 3")
        self.assertRegex(text, r"healthy, called a fault\s+0 of 3\s+1 of 3")
        self.assertRegex(text, r"answers that passed the check\s+0 of 30\s+28 of 30")

    def test_nothing_to_show_is_an_error(self):
        with self.assertRaises(KitError):
            report.families_table([])


if __name__ == "__main__":
    unittest.main()
