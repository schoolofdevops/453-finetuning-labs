"""find_bundle looks in the seed folder, then in the validation folder next to it (module 9)."""
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core.bundle import find_bundle

SEED = Path(__file__).resolve().parents[2] / "shared" / "bundles" / "seed"


class FindInValidation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "seed" / "inc-0001").mkdir(parents=True)
        (self.root / "val" / "inc-7001").mkdir(parents=True)

    def test_seed_id_still_found(self):
        self.assertEqual(find_bundle("inc-0001", self.root / "seed"), self.root / "seed" / "inc-0001")

    def test_validation_id_found_next_to_the_seed_folder(self):
        self.assertEqual(find_bundle("inc-7001", self.root / "seed"), self.root / "val" / "inc-7001")

    def test_unknown_id_still_refused(self):
        with self.assertRaises(KitError):
            find_bundle("inc-9999", self.root / "seed")

    def test_published_validation_bundles_are_found(self):
        self.assertEqual(find_bundle("inc-7030", SEED).name, "inc-7030")
        self.assertEqual(find_bundle("inc-7030", SEED).parent.name, "val")


if __name__ == "__main__":
    unittest.main()
