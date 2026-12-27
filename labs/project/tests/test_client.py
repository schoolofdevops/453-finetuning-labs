"""Tests for ftkit.core.client."""
import json
import unittest

from ftkit.core import KitError
from ftkit.core.client import ask

from fakeserver import FakeServer

OK = (200, {"choices": [{"message": {"role": "assistant", "content": "the answer"}}]})
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


class Ask(unittest.TestCase):
    def test_posts_pinned_decoding_and_returns_text(self):
        with FakeServer({("POST", "/v1/chat/completions"): OK}) as srv:
            text = ask(MESSAGES, base_url=srv.url, max_tokens=64)
        self.assertEqual(text, "the answer")
        body = srv.requests[0]["body"]
        self.assertEqual(body["messages"], MESSAGES)
        self.assertEqual((body["max_tokens"], body["temperature"], body["top_p"], body["seed"]), (64, 0, 1, 453))

    def test_override_temperature_and_seed(self):
        with FakeServer({("POST", "/v1/chat/completions"): OK}) as srv:
            ask(MESSAGES, base_url=srv.url, max_tokens=8, temperature=0.8, seed=7)
        body = srv.requests[0]["body"]
        self.assertEqual((body["temperature"], body["seed"]), (0.8, 7))

    def test_server_error_message_is_surfaced(self):
        err = {"error": {"message": "request (13280 tokens) exceeds the available context size (8192 tokens)"}}
        with FakeServer({("POST", "/v1/chat/completions"): (400, err)}) as srv:
            with self.assertRaises(KitError) as cm:
                ask(MESSAGES, base_url=srv.url, max_tokens=8)
        self.assertIn("exceeds the available context size", str(cm.exception))

    def test_no_server_is_a_kit_error(self):
        with self.assertRaises(KitError) as cm:
            ask(MESSAGES, base_url="http://127.0.0.1:9", max_tokens=8)
        self.assertIn("ft serve", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
