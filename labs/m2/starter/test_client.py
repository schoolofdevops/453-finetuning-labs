"""Tests for your ask() function.

Run from labs/:

    uv run python -m unittest m2/starter/test_client.py

The tests start a small fake server on your machine, call ask() against it and look at the
request that arrived. No model is needed. By default they test m2/starter/client.py. To run
the same tests against another file, set CLIENT:

    CLIENT=m2/solution/client.py uv run python -m unittest m2/starter/test_client.py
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


def load_client():
    path = Path(os.environ.get("CLIENT") or Path(__file__).resolve().parent / "client.py")
    spec = importlib.util.spec_from_file_location("client_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeModelServer:
    """Answers every POST with a chat reply and records what it received."""

    def __init__(self):
        self.path = None
        self.body = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                outer.path = self.path
                outer.body = json.loads(self.rfile.read(length))
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": REPLY_TEXT}}]}).encode()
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


class TestAsk(unittest.TestCase):
    def setUp(self):
        self.server = FakeModelServer()
        self.addCleanup(self.server.close)
        self.client = load_client()

    def call_ask(self, max_tokens=123):
        try:
            return self.client.ask(MESSAGES, base_url=self.server.url, max_tokens=max_tokens)
        except NotImplementedError:
            self.fail("ask() is not written yet. Open m2/starter/client.py and write the function body.")

    def test_posts_to_the_chat_completions_endpoint(self):
        self.call_ask()
        self.assertEqual(self.server.path, "/v1/chat/completions",
                         "ask() must send a POST to base_url + '/v1/chat/completions'.")

    def test_sends_the_messages_unchanged(self):
        self.call_ask()
        self.assertEqual(self.server.body.get("messages"), MESSAGES,
                         'The request body must have a "messages" field holding the list you were given, unchanged.')

    def test_sends_max_tokens(self):
        self.call_ask(max_tokens=123)
        self.assertEqual(self.server.body.get("max_tokens"), 123,
                         'The request body must have "max_tokens" set to the max_tokens argument.')

    def test_sends_temperature_zero(self):
        self.call_ask()
        self.assertEqual(self.server.body.get("temperature"), 0,
                         'The request must set "temperature": 0 so that the same input gives the same answer.')

    def test_sends_top_p_one_and_seed_453(self):
        self.call_ask()
        self.assertEqual(self.server.body.get("top_p"), 1, 'The request must set "top_p": 1.')
        self.assertEqual(self.server.body.get("seed"), 453, 'The request must set "seed": 453, the seed used in every lab.')

    def test_returns_the_text_of_the_first_choice(self):
        answer = self.call_ask()
        self.assertIsInstance(answer, str,
                              'ask() must return a string: the text found at reply["choices"][0]["message"]["content"].')
        self.assertEqual(answer, REPLY_TEXT)


if __name__ == "__main__":
    unittest.main()
