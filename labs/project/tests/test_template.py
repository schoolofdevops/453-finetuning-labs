"""Tests for ftkit.core.template and `ft template show`."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ftkit import cli
from ftkit.core import KitError, template

from fakeserver import FakeServer, render_prompt

MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Render(unittest.TestCase):
    def test_round_trip_returns_the_servers_prompt_and_sends_the_messages(self):
        with FakeServer({}) as srv:
            text = template.render(MESSAGES, base_url=srv.url)
        self.assertEqual(text, render_prompt(MESSAGES))
        self.assertEqual(srv.requests[0]["path"], "/apply-template")
        self.assertEqual(srv.requests[0]["body"], {"messages": MESSAGES})

    def test_unreachable_server_says_how_to_start_it(self):
        with self.assertRaises(KitError) as cm:
            template.render(MESSAGES, base_url="http://127.0.0.1:9")
        self.assertIn("uv run ft serve --model", str(cm.exception))

    def test_http_error_uses_the_servers_message(self):
        with FakeServer({("POST", "/apply-template"): (400, {"error": {"message": "bad messages"}})}) as srv:
            with self.assertRaises(KitError) as cm:
                template.render(MESSAGES, base_url=srv.url)
        self.assertEqual(str(cm.exception), "bad messages")


class TemplateCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.cache = self.dir / "cache"
        self.cache.mkdir()
        patch = mock.patch("ftkit.cli.cache_dir", return_value=self.cache)
        patch.start()
        self.addCleanup(patch.stop)

    def serve_as(self, key, url):
        (self.cache / "server.json").write_text(json.dumps(
            {"pid": os.getpid(), "url": url, "ctx": 8192, "model": str(self.dir / "none.gguf"), "key": key}))

    def write(self, name, value):
        path = self.dir / name
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return str(path)

    def test_prints_the_prompt_for_a_message_list(self):
        with FakeServer({}) as srv:
            self.serve_as("base", srv.url)
            code, out, _ = run("template", "show", self.write("m.json", MESSAGES))
        self.assertEqual((code, out), (0, render_prompt(MESSAGES)))

    def test_accepts_a_conversation_object(self):
        conv = {"schema": "conversation/1", "id": "c1", "messages": MESSAGES}
        with FakeServer({}) as srv:
            self.serve_as("base-small", srv.url)
            code, out, _ = run("template", "show", "--model", "base-small", self.write("c.json", conv))
        self.assertEqual((code, out), (0, render_prompt(MESSAGES)))

    def test_prompt_is_printed_exactly_without_an_extra_newline(self):
        route = {("POST", "/apply-template"): (200, {"prompt": "abc"})}
        with FakeServer(route) as srv:
            self.serve_as("base", srv.url)
            self.assertEqual(run("template", "show", self.write("m.json", MESSAGES))[1], "abc")

    def test_no_server_exits_2(self):
        code, out, err = run("template", "show", "--model", "base-alt", self.write("m.json", MESSAGES))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("no server is running. Start it with: uv run ft serve --model base-alt", err)

    def test_wrong_model_exits_2(self):
        with FakeServer({}) as srv:
            self.serve_as("base-small", srv.url)
            code, _, err = run("template", "show", self.write("m.json", MESSAGES))
        self.assertEqual(code, 2)
        self.assertIn("the running server holds base-small, not base. Run: uv run ft serve --stop, "
                      "then: uv run ft serve --model base", err)

    def test_bad_input_files_exit_2(self):
        with FakeServer({}) as srv:
            self.serve_as("base", srv.url)
            for value in ("{oops", '{"nothing": 1}', '"text"', '{"messages": "x"}', "[1, 2]", "[]", '[{"role": "user"}]'):
                code, _, err = run("template", "show", self.write("bad.json", value))
                self.assertEqual(code, 2, value)
                self.assertIn("bad.json", err)
            code, _, err = run("template", "show", str(self.dir / "missing.json"))
            self.assertEqual(code, 2)
            self.assertIn("missing.json", err)
            self.assertEqual(srv.requests, [])

    def test_unknown_model_key_exits_2(self):
        code, _, err = run("template", "show", "--model", "nope", self.write("m.json", MESSAGES))
        self.assertEqual(code, 2)
        self.assertIn("nope", err)


class ServeStatusKey(unittest.TestCase):
    def test_status_prints_the_model_key(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("ftkit.cli.cache_dir", return_value=Path(tmp)):
            (Path(tmp) / "server.json").write_text(json.dumps(
                {"pid": os.getpid(), "url": "http://x", "ctx": 8192, "model": str(Path(tmp) / "m.gguf"), "key": "base-small"}))
            code, out, _ = run("serve", "--status")
        self.assertEqual(code, 0)
        self.assertIn("model: base-small", out.splitlines())


if __name__ == "__main__":
    unittest.main()
