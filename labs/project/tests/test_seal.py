"""Tests for ftkit.core.seal: recording and checking the sealed test archive's checksum."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError, seal


class Seal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.payload = b"not really an archive"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.archive = self.dir / "test-demo.tar.gz"
        self.archive.write_bytes(self.payload)
        self.checksum = self.dir / "test-demo.sha256"
        self.checksum.write_text(f"{self.digest}  test-demo.tar.gz\n", encoding="utf-8")

    def test_reads_the_checksum_and_the_dataset_name(self):
        self.assertEqual(seal.read_checksum(self.checksum), ("demo", self.digest, "test-demo.tar.gz"))

    def test_missing_file(self):
        with self.assertRaisesRegex(KitError, "no checksum file"):
            seal.read_checksum(self.dir / "test-none.sha256")

    def test_malformed_line(self):
        self.checksum.write_text("abc  test-demo.tar.gz\n")
        with self.assertRaisesRegex(KitError, "64"):
            seal.read_checksum(self.checksum)

    def test_the_name_must_say_which_dataset(self):
        other = self.dir / "checksum.txt"
        other.write_text(self.checksum.read_text())
        with self.assertRaisesRegex(KitError, "test-<dataset>.sha256"):
            seal.read_checksum(other)

    def test_recording_without_the_archive_keeps_what_the_school_gave(self):
        out = self.dir / "work" / "sealed.json"
        doc = seal.check(self.checksum, record=out)
        saved = json.loads(out.read_text())
        self.assertEqual(saved, doc)
        self.assertEqual((doc["schema"], doc["dataset"], doc["sha256"], doc["archive"], doc["opened"], doc["verified"]),
                         ("sealed/1", "demo", self.digest, "test-demo.tar.gz", False, None))

    def test_the_archive_is_hashed_and_never_opened(self):
        self.archive.write_bytes(self.payload)  # not a tar file: hashing must not care
        doc = seal.check(self.checksum, archive=self.archive)
        self.assertTrue(doc["verified"])

    def test_a_changed_archive_is_refused(self):
        self.archive.write_bytes(self.payload + b"!")
        with self.assertRaisesRegex(KitError, "does not match"):
            seal.check(self.checksum, archive=self.archive)

    def test_a_missing_archive_is_refused(self):
        with self.assertRaisesRegex(KitError, "no such archive"):
            seal.check(self.checksum, archive=self.dir / "gone.tar.gz")

    def test_the_test_set_cannot_be_opened_yet(self):
        with self.assertRaisesRegex(KitError, "sealed until module 15"):
            seal.refuse_open()


if __name__ == "__main__":
    unittest.main()
