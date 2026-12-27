"""Tests for ftkit.core.tokens."""
import unittest

from ftkit.core.tokens import count_line, show, tokenize

from fakeserver import FakeServer

REPLY = {"tokens": [{"id": 1, "piece": "The"}, {"id": 2, "piece": " parcel"}, {"id": 3, "piece": ".\n"}]}


class Tokens(unittest.TestCase):
    def test_tokenize_sends_content_with_pieces(self):
        with FakeServer({("POST", "/tokenize"): (200, REPLY)}) as srv:
            pieces = tokenize("The parcel.\n", srv.url)
        self.assertEqual(pieces, ["The", " parcel", ".\n"])
        self.assertEqual(srv.requests[0]["body"], {"content": "The parcel.\n", "with_pieces": True})

    def test_non_text_piece_given_as_bytes_is_decoded(self):
        reply = {"tokens": [{"id": 1, "piece": [226, 130]}]}
        with FakeServer({("POST", "/tokenize"): (200, reply)}) as srv:
            self.assertEqual(len(tokenize("x", srv.url)), 1)

    def test_show_makes_spaces_and_newlines_visible(self):
        self.assertEqual(show(["The", " parcel", ".\n"]), "The | ·parcel | .\\n")

    def test_count_line(self):
        self.assertEqual(count_line(3, "abcd"), "3 tokens, 4 characters")
        self.assertEqual(count_line(1, "a"), "1 token, 1 character")


if __name__ == "__main__":
    unittest.main()
