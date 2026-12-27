"""Tests for ftkit.cli: exit codes and output, in process."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ftkit import cli

from fakeserver import FakeServer

OK = (200, {"choices": [{"message": {"role": "assistant", "content": "an answer"}}]})


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Usage(unittest.TestCase):
    def test_no_subcommand_exits_2_with_usage(self):
        code, out, err = run()
        self.assertEqual(code, 2)
        self.assertIn("usage", (out + err).lower())

    def test_unknown_subcommand_exits_2(self):
        self.assertEqual(run("frobnicate")[0], 2)

    def test_bad_module_exits_2(self):
        self.assertEqual(run("pins", "--module", "two")[0], 2)


class AskCli(unittest.TestCase):
    def test_dry_run_prints_messages_and_calls_nothing(self):
        with mock.patch("ftkit.cli.server_url", return_value="http://127.0.0.1:9"):
            code, out, _ = run("ask", "--bundle", "inc-0001", "--dry-run")
        self.assertEqual(code, 0)
        for n in ("E1", "E2", "E3", "E4"):
            self.assertIn(f"[{n}] ", out)
        self.assertIn("You are an assistant for on-call engineers.", out)
        self.assertNotIn("reference", out.lower().replace("referenced", ""))

    def test_ask_prints_the_answer(self):
        with FakeServer({("POST", "/v1/chat/completions"): OK}) as srv, \
                mock.patch("ftkit.cli.server_url", return_value=srv.url):
            code, out, _ = run("ask", "--bundle", "inc-0001")
        self.assertEqual((code, out.strip()), (0, "an answer"))
        sent = srv.requests[0]["body"]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user"])

    def test_no_server_exits_2(self):
        with mock.patch("ftkit.cli.server_url", return_value="http://127.0.0.1:9"):
            code, _, err = run("ask", "--bundle", "inc-0001")
        self.assertEqual(code, 2)
        self.assertIn("ft serve", err)

    def test_server_error_message_goes_to_stderr(self):
        e = {"error": {"message": "request (9 tokens) exceeds the available context size (4 tokens)"}}
        with FakeServer({("POST", "/v1/chat/completions"): (400, e)}) as srv, \
                mock.patch("ftkit.cli.server_url", return_value=srv.url):
            code, out, err = run("ask", "--bundle", "inc-0001")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("exceeds the available context size", err)

    def test_impl_is_used_and_stub_failure_is_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.py"
            good.write_text("def ask(messages, *, base_url, max_tokens):\n    return 'from impl'\n")
            stub = Path(tmp) / "stub.py"
            stub.write_text("def ask(messages, *, base_url, max_tokens):\n    raise NotImplementedError('write ask()')\n")
            with mock.patch("ftkit.cli.server_url", return_value="http://127.0.0.1:9"):
                code, out, _ = run("ask", "--bundle", "inc-0001", "--impl", str(good))
                self.assertEqual((code, out.strip()), (0, "from impl"))
                code, _, err = run("ask", "--bundle", "inc-0001", "--impl", str(stub))
                self.assertEqual(code, 2)
                self.assertIn("write ask()", err)
                self.assertEqual(run("ask", "--bundle", "inc-0001", "--impl", str(good), "--seed", "1")[0], 2)
                self.assertEqual(run("ask", "--bundle", "inc-0001", "--impl", str(Path(tmp) / "none.py"))[0], 2)

    def test_unknown_prompt_exits_2(self):
        self.assertEqual(run("ask", "--bundle", "inc-0001", "--prompt", "nope", "--dry-run")[0], 2)


class TokensCli(unittest.TestCase):
    def test_tokens_and_count(self):
        reply = {"tokens": [{"id": 1, "piece": "Hi"}, {"id": 2, "piece": " there"}]}
        with tempfile.TemporaryDirectory() as tmp, FakeServer({("POST", "/tokenize"): (200, reply)}) as srv, \
                mock.patch("ftkit.cli.server_url", return_value=srv.url):
            f = Path(tmp) / "t.txt"
            f.write_text("Hi there")
            code, out, _ = run("tokens", str(f))
            self.assertEqual(code, 0)
            self.assertEqual(out.splitlines(), ["Hi | ·there", "2 tokens, 8 characters"])
            self.assertEqual(run("tokens", str(f), "--count")[1], "2 tokens, 8 characters\n")

    def test_missing_file_exits_2(self):
        self.assertEqual(run("tokens", "/no/such/file.txt")[0], 2)


class CheckCli(unittest.TestCase):
    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run("check", tmp)[0], 0)
            (Path(tmp) / "a.json").write_text('{"schema": "x/1"}')
            code, out, _ = run("check", tmp)
            self.assertEqual(code, 0)
            self.assertIn("1 file", out)
            (Path(tmp) / "b.json").write_text("{}")
            self.assertEqual(run("check", tmp)[0], 1)
            self.assertEqual(run("check", str(Path(tmp) / "missing"))[0], 2)


class ServeCli(unittest.TestCase):
    def test_status_and_stop_with_nothing_running(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("ftkit.cli.cache_dir", return_value=Path(tmp)):
            code, out, _ = run("serve", "--status")
            self.assertEqual(code, 0)
            self.assertIn("not running", out)
            code, out, _ = run("serve", "--stop")
            self.assertEqual(code, 0)
            self.assertIn("no server", out.lower())

    def test_serve_without_model_file_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("ftkit.cli.cache_dir", return_value=Path(tmp)):
            code, _, err = run("serve")
            self.assertEqual(code, 2)
            self.assertIn("setup.sh", err)


if __name__ == "__main__":
    unittest.main()
