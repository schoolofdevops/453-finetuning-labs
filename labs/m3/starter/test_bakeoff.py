"""Tests for your send() function.

Run from labs/:

    uv run python -m unittest m3/starter/test_bakeoff.py

The tests start a small fake server on your machine, call send() against it and look at the
request that arrived. No model is needed. By default they test m3/starter/bakeoff.py. To run
the same tests against another file, set BAKEOFF:

    BAKEOFF=m3/solution/bakeoff.py uv run python -m unittest m3/starter/test_bakeoff.py
"""
import importlib.util
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPLY_TEXT = "The pod is missing an environment variable."
MESSAGES = [
    {"role": "system", "content": "You are an assistant for on-call engineers."},
    {"role": "user", "content": "[E1] events (captured at +120s)\nBack-off restarting failed container"},
]


def load_bakeoff():
    path = Path(os.environ.get("BAKEOFF") or Path(__file__).resolve().parent / "bakeoff.py")
    spec = importlib.util.spec_from_file_location("bakeoff_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeModelServer:
    """Answers a chat request and a plain completion request, and records what it received."""

    def __init__(self):
        self.path = None
        self.body = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                outer.path = self.path
                outer.body = json.loads(self.rfile.read(length))
                if self.path == "/completion":
                    reply = {"content": REPLY_TEXT, "stop_type": "limit"}
                else:
                    reply = {"choices": [{"message": {"role": "assistant", "content": REPLY_TEXT}}]}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class TestSend(unittest.TestCase):
    def setUp(self):
        self.server = FakeModelServer()
        self.addCleanup(self.server.close)
        self.bakeoff = load_bakeoff()
        self.bakeoff.BASE_URL = self.server.url

    def call_send(self):
        return self.bakeoff.send(MESSAGES)

    def test_posts_to_the_chat_completions_endpoint(self):
        self.call_send()
        self.assertEqual(
            self.server.path, "/v1/chat/completions",
            f"the request went to {self.server.path}. A request to /completion carries plain text, so the server "
            "adds no chat template. Send the messages to /v1/chat/completions (the kit's ask() does that).")

    def test_sends_the_messages_unchanged(self):
        self.call_send()
        self.assertEqual(self.server.body.get("messages"), MESSAGES,
                         'the request body must have a "messages" field holding the list you were given, with the roles '
                         "kept. Do not join the messages into one text.")

    def test_sends_the_fixed_settings(self):
        self.call_send()
        body = self.server.body
        self.assertEqual(body.get("max_tokens"), 120, 'the request must set "max_tokens" to MAX_TOKENS (120).')
        self.assertEqual(body.get("temperature"), 0, 'the request must set "temperature": 0.')
        self.assertEqual(body.get("top_p"), 1, 'the request must set "top_p": 1.')
        self.assertEqual(body.get("seed"), 453, 'the request must set "seed": 453, the seed used in every lab.')

    def test_returns_the_text_of_the_reply(self):
        answer = self.call_send()
        self.assertIsInstance(answer, str, "send() must return the text of the answer as a string.")
        self.assertEqual(answer, REPLY_TEXT)


if __name__ == "__main__":
    unittest.main()
