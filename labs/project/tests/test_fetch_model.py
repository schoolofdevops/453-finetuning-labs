"""Tests for tools/fetch-model.sh on a throwaway labs/ folder. Nothing is downloaded."""
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "fetch-model.sh"
DATA = b"tiny model file"


def run(cwd, *args):
    done = subprocess.run(["bash", str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True, timeout=120)
    return done.returncode, done.stdout, done.stderr


class FetchModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.labs = Path(self.tmp.name)
        (self.labs / "tools").mkdir()
        (self.labs / "pyproject.toml").write_text("[project]\nname = 'x'\n")
        gguf = {"repo": "o/m-GGUF", "revision": "b" * 40, "file": "m-Q4.gguf", "precision": "q4_k_m",
                "sha256": hashlib.sha256(DATA).hexdigest(), "bytes": len(DATA)}
        pins = {"models": {"alpha": {"repo": "o/m", "revision": "a" * 40, "gguf": gguf}}}
        (self.labs / "pins.json").write_text(json.dumps(pins))
        self.model = self.labs / ".cache" / "models" / "alpha-q4_k_m.gguf"
        self.card = self.labs / ".cache" / "cards" / "alpha.md"
        for path, data in ((self.model, DATA), (self.card, b"# card\n")):
            path.parent.mkdir(parents=True)
            path.write_bytes(data)

    def test_present_file_and_card_are_verified_without_download(self):
        code, out, err = run(self.labs, "alpha")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.splitlines(), ["model alpha verified: .cache/models/alpha-q4_k_m.gguf (0.00 GB)",
                                            "card saved: .cache/cards/alpha.md"])

    def test_checksum_mismatch_exits_2_and_keeps_the_file(self):
        self.model.write_bytes(b"something else")
        code, out, err = run(self.labs, "alpha")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("does not match the pinned checksum", err)
        self.assertIn("Move it away", err)
        self.assertEqual(self.model.read_bytes(), b"something else")

    def test_unknown_key_exits_2_and_lists_the_known_ones(self):
        code, out, err = run(self.labs, "nope")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("nope", err)
        self.assertIn("alpha", err)

    def test_missing_key_exits_2_with_usage(self):
        code, _, err = run(self.labs)
        self.assertEqual(code, 2)
        self.assertIn("usage", err.lower())

    def test_wrong_folder_exits_2(self):
        code, _, err = run(self.labs / "tools", "alpha")
        self.assertEqual(code, 2)
        self.assertIn("labs/", err)


if __name__ == "__main__":
    unittest.main()
