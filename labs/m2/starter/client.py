"""Your client for the local model server.

ask() sends a conversation to the server and returns the text the model wrote.
Test it from labs/:  uv run python -m unittest m2/starter/test_client.py
"""


def ask(messages: list[dict], *, base_url: str, max_tokens: int) -> str:
    """Send `messages` to the chat endpoint at `base_url` and return the answer text.

    messages   a list of {"role": "system" | "user" | "assistant", "content": "..."}
    base_url   where the server listens, for example "http://127.0.0.1:8453"
    max_tokens the most tokens the model may write in its answer
    """
    raise NotImplementedError("write ask() in m2/starter/client.py")
