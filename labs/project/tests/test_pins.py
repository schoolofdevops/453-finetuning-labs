"""Tests for ftkit.core.pins."""
import unittest

from ftkit.core import KitError
from ftkit.core.pins import labs_root, load_pins, module_number, probe_tool, report


class Pins(unittest.TestCase):
    def setUp(self):
        self.pins = load_pins(labs_root() / "pins.json")

    def test_real_pins_file_has_the_base_model_and_server(self):
        self.assertEqual(self.pins["schema"], "pins/1")
        self.assertEqual(self.pins["seed"], 453)
        self.assertEqual(len(self.pins["models"]["base"]["revision"]), 40)
        self.assertEqual(self.pins["server"]["port"], 8453)

    def test_three_models_are_pinned_with_full_fields(self):
        self.assertEqual(list(self.pins["models"]), ["base", "base-small", "base-alt"])
        small, alt = self.pins["models"]["base-small"], self.pins["models"]["base-alt"]
        self.assertEqual(small["repo"], "Qwen/Qwen3-0.6B")
        self.assertEqual(alt["licence"], "MIT")
        self.assertEqual(alt["gguf"]["bytes"], 2491874272)
        for model in self.pins["models"].values():
            self.assertEqual(len(model["revision"]), 40)
            self.assertEqual(len(model["gguf"]["revision"]), 40)
            self.assertEqual(len(model["gguf"]["sha256"]), 64)
            self.assertIsInstance(model["parameters"], int)

    def test_report_shows_parameter_count_on_the_revision_line(self):
        text, _ = report(self.pins, None, lambda probe: "v")
        self.assertIn(f"licence Apache-2.0, 2,031,739,904 parameters", text)
        self.assertIn("licence MIT, 3,836,021,760 parameters", text)

    def test_report_omits_parameters_when_the_pin_has_none(self):
        pins = {"python": "3.12", "seed": 1, "decoding": {"temperature": 0, "top_p": 1, "max_new_tokens": 5},
                "limits": {"max_input_tokens": 1, "context_tokens": 2},
                "models": {"m": {"repo": "a/b", "revision": "r", "licence": "MIT",
                                 "gguf": {"file": "f", "precision": "q", "bytes": 1}}}}
        text, _ = report(pins, None)
        self.assertIn("  revision r, licence MIT\n", text)

    def test_last_two_lines_are_decoding_and_limits(self):
        lines = report(self.pins, None, lambda probe: "v")[0].splitlines()
        self.assertEqual(lines[-2], "decoding: temperature 0, top_p 1, max_new_tokens 512")
        self.assertEqual(lines[-1], "limits: max_input_tokens 7168, context_tokens 8192")

    def test_module_number(self):
        self.assertEqual(module_number("m2"), 2)
        self.assertEqual(module_number("m12"), 12)
        with self.assertRaises(KitError):
            module_number("two")

    def test_probe_returns_first_line_or_none_when_missing(self):
        self.assertEqual(probe_tool("python3 -c 'print(1); print(2)'"), "1")
        self.assertIsNone(probe_tool("no-such-tool-xyz --version"))

    def test_report_lists_model_decoding_and_limits(self):
        text, missing = report(self.pins, None, lambda probe: "version: 9")
        base = self.pins["models"]["base"]
        for expected in (base["repo"], base["revision"], base["licence"], base["gguf"]["file"],
                         base["gguf"]["precision"], "1.11 GB", "max_new_tokens 512",
                         "context_tokens 8192", "version: 9", "seed 453"):
            self.assertIn(expected, text)
        self.assertEqual(missing, [])

    def test_missing_tool_is_reported_but_only_required_from_its_module(self):
        text, missing = report(self.pins, None, lambda probe: None)
        self.assertIn("not found", text)
        self.assertEqual(missing, [])
        self.assertEqual(report(self.pins, "m2", lambda probe: None)[1], ["llama.cpp"])
        self.assertEqual(report(self.pins, "m1", lambda probe: None)[1], [])


if __name__ == "__main__":
    unittest.main()
