"""The kit's own `ask`: one chat request to the local model server (contract section 8)."""
import json
import urllib.error
import urllib.request

from . import KitError

TIMEOUT_S = 900  # a request on a CPU-only laptop can take minutes


def ask(messages, *, base_url, max_tokens, temperature=0, seed=453):
    """Send `messages` to the server and return the text of the answer.

    The defaults are the pinned decoding settings: temperature 0, top_p 1, seed 453.
    temperature and seed can be overridden here (not in the learner's version).
    """
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 1, "seed": seed}
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        raise KitError(server_message(exc)) from None
    except urllib.error.URLError as exc:
        raise KitError(f"cannot reach the server at {base_url} ({exc.reason}). Start it with: uv run ft serve") from None
    return reply["choices"][0]["message"]["content"]


def server_message(http_error):
    """The server's own error message from a failed request, or the HTTP status line."""
    try:
        return json.load(http_error)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return f"the server answered HTTP {http_error.code} {http_error.reason}"
