"""Shows how a text splits into tokens, using the running server's tokenizer."""
import json
import urllib.error
import urllib.request

from . import KitError
from .client import server_message


def tokenize(text, base_url):
    """Return the token pieces of `text` as a list of strings."""
    request = urllib.request.Request(
        f"{base_url}/tokenize",
        data=json.dumps({"content": text, "with_pieces": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        raise KitError(server_message(exc)) from None
    except urllib.error.URLError as exc:
        raise KitError(f"cannot reach the server at {base_url} ({exc.reason}). Start it with: uv run ft serve") from None
    pieces = []
    for token in reply["tokens"]:
        piece = token["piece"]
        if isinstance(piece, list):  # a piece that is not valid text comes back as bytes
            piece = bytes(piece).decode("utf-8", errors="replace")
        pieces.append(piece)
    return pieces


def show(pieces):
    """One line: pieces joined by ' | ', with spaces as a middle dot and newlines as \\n."""
    visible = (p.replace(" ", "·").replace("\n", "\\n").replace("\t", "\\t") for p in pieces)
    return " | ".join(visible)


def count_line(tokens, text):
    return f"{tokens} {'token' if tokens == 1 else 'tokens'}, {len(text)} {'character' if len(text) == 1 else 'characters'}"
