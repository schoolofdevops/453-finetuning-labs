"""Renders a conversation through the chat template of the model the server holds."""
import json
import urllib.error
import urllib.request
from pathlib import Path

from . import KitError
from .client import server_message


def load_messages(path):
    """Read a JSON list of {role, content} messages, or an object with a `messages` list."""
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except IsADirectoryError:
        raise KitError(f"{path} is a folder, not a messages file") from None
    except json.JSONDecodeError as exc:
        raise KitError(f"{path} is not valid JSON ({exc.msg} at line {exc.lineno}, column {exc.colno})") from None
    if isinstance(value, dict):
        value = value.get("messages")
    if not isinstance(value, list) or not value:
        raise KitError(f'{path} must hold a list of messages, or an object with a non-empty "messages" list')
    for number, message in enumerate(value, 1):
        if not (isinstance(message, dict) and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)):
            raise KitError(f'message {number} in {path} needs a "role" and a "content", both text')
    return value


def render(messages, *, base_url):
    """Return the prompt text the server builds from `messages` (POST /apply-template)."""
    request = urllib.request.Request(
        f"{base_url}/apply-template",
        data=json.dumps({"messages": messages}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        raise KitError(server_message(exc)) from None
    except urllib.error.URLError as exc:
        raise KitError(f"cannot reach the server at {base_url} ({exc.reason}). Start it with: uv run ft serve --model KEY") from None
    return reply["prompt"]
