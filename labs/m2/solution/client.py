"""The completed client for the local model server."""
import json
import urllib.request


def ask(messages: list[dict], *, base_url: str, max_tokens: int) -> str:
    """Send `messages` to the chat endpoint at `base_url` and return the answer text."""
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,  # always pick the most likely next token: the same input gives the same answer
        "top_p": 1,        # keep every candidate token in play
        "seed": 453,       # the seed used in every lab
    }
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        reply = json.load(response)
    return reply["choices"][0]["message"]["content"]
