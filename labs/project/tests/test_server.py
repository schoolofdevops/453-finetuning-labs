"""Tests for ftkit.core.server, using a fake `llama-server` script. No model is loaded."""
import copy
import json
import os
import socket
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from ftkit.core import KitError
from ftkit.core import server
from ftkit.core.pins import labs_root, load_pins

FAKE = """#!{python}
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status":"ok"}}')
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name) / "cache"
        (self.cache / "models").mkdir(parents=True)
        self.model = self.cache / "models" / "base-q4_k_m.gguf"
        self.model.write_bytes(b"x" * 2048)
        self.bin = Path(self.tmp.name) / "fake-llama-server"
        self.bin.write_text(FAKE.format(python=sys.executable))
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IXUSR)
        self.pins = copy.deepcopy(load_pins(labs_root() / "pins.json"))
        self.pins["server"]["port"] = free_port()
        self.addCleanup(self._stop_quietly)

    def _stop_quietly(self):
        try:
            server.stop(self.cache)
        except KitError:
            pass

    def start(self, **kw):
        return server.start(self.pins, "base", self.cache, binary=str(self.bin), timeout=15, **kw)

    def test_missing_model_file_tells_the_learner_to_run_setup(self):
        self.model.unlink()
        with self.assertRaises(KitError) as cm:
            self.start()
        self.assertIn("setup.sh", str(cm.exception))
        self.assertIn("Run the module's setup script from labs/ (for example: bash m2/setup.sh) to download it.", str(cm.exception))

    def test_missing_binary(self):
        with self.assertRaises(KitError) as cm:
            server.start(self.pins, "base", self.cache, binary="no-such-llama-xyz", timeout=2)
        self.assertIn("no-such-llama-xyz", str(cm.exception))

    def test_port_in_use_names_the_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", self.pins["server"]["port"]))
            s.listen()
            with self.assertRaises(KitError) as cm:
                self.start()
        self.assertIn(str(self.pins["server"]["port"]), str(cm.exception))

    def test_unknown_model_key(self):
        with self.assertRaises(KitError):
            server.start(self.pins, "nope", self.cache, binary=str(self.bin), timeout=2)

    def test_start_status_second_start_and_stop(self):
        url = self.start(ctx=4096)
        self.assertEqual(url, f"http://127.0.0.1:{self.pins['server']['port']}")
        st = server.status(self.cache)
        self.assertTrue(st["running"])
        self.assertEqual(st["ctx"], 4096)
        self.assertEqual(st["url"], url)
        self.assertGreater(st["rss_gb"], 0)
        saved = json.loads((self.cache / "server.json").read_text())
        self.assertEqual(saved["pid"], st["pid"])
        with self.assertRaises(KitError) as cm:
            self.start()
        self.assertIn("already running", str(cm.exception))
        self.assertTrue(server.stop(self.cache))
        self.assertFalse(server.status(self.cache)["running"])
        self.assertFalse((self.cache / "server.json").exists())

    def test_stop_with_nothing_running_returns_false(self):
        self.assertFalse(server.stop(self.cache))

    def test_stale_settings_file_counts_as_not_running(self):
        (self.cache / "server.json").write_text(json.dumps({"pid": 2 ** 22 + 12345, "url": "x", "ctx": 1}))
        self.assertFalse(server.status(self.cache)["running"])

    def test_server_that_never_becomes_healthy_is_a_kit_error(self):
        bad = Path(self.tmp.name) / "bad-llama"
        bad.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
        bad.chmod(bad.stat().st_mode | stat.S_IXUSR)
        with self.assertRaises(KitError) as cm:
            server.start(self.pins, "base", self.cache, binary=str(bad), timeout=1.5)
        self.assertIn("server.log", str(cm.exception))
        self.assertFalse(server.status(self.cache)["running"])


if __name__ == "__main__":
    unittest.main()
