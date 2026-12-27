"""Send the four fixed prompts to the model that is being served and keep the answers.

Run from labs/ (the model must be served first: uv run ft serve --model <key>):

    uv run python m3/starter/bakeoff.py <model-key>                  # all four prompts, answers saved
    uv run python m3/starter/bakeoff.py <model-key> --only p1-cause  # one prompt, printed in full, nothing saved
    uv run python m3/starter/bakeoff.py <model-key> --raw <file>     # send a text file as it is, with no template
    uv run python m3/starter/bakeoff.py --table                      # the saved answers of every model, side by side

You write one function, send(). Everything else is supplied.
Exit codes: 0 done; 2 it could not do its job (wrong folder, no server, wrong model, server error).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from ftkit.core import KitError
from ftkit.core.client import ask
from ftkit.core.pins import cache_dir, load_pins
from ftkit.core.server import status

BASE_URL = "http://127.0.0.1:8453"
MAX_TOKENS = 120
PROMPTS = Path("m3/supplied/prompts")
WORK = Path("m3/work")
KEYS = ["base", "base-small", "base-alt"]


def send(messages):
    """Send one conversation to the served model and return the text of its answer."""
    raise NotImplementedError("write send() in m3/starter/bakeoff.py")


# ---- Supplied from here on -------------------------------------------------------------


def one_line(text, limit):
    text = " ".join(text.split())
    return text[:limit] + " ..." if len(text) > limit else text


def load_prompts():
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(PROMPTS.glob("*.json"))]


def check_server(key):
    """Return an error message when the served model is not `key`, else None."""
    if key not in load_pins()["models"]:
        return f"unknown model key {key!r}; pins.json has: {', '.join(load_pins()['models'])}"
    state = status(cache_dir())
    if not state["running"]:
        return f"no server is running. Start it with: uv run ft serve --model {key}"
    if state.get("key") != key:
        return (f"the running server holds {state.get('key')}, not {key}. "
                f"Run: uv run ft serve --stop, then: uv run ft serve --model {key}")
    return None


def timed_send(messages):
    start = time.monotonic()
    text = send(messages)
    return text, round(time.monotonic() - start, 1)


def run_all(key):
    rows = []
    for prompt in load_prompts():
        text, seconds = timed_send(prompt["messages"])
        print(f"{prompt['id']}  {seconds:.1f} s")
        print("    " + one_line(text, 300))
        rows.append({"schema": "bakeoff/1", "model_key": key, "prompt_id": prompt["id"], "seconds": seconds, "text": text})
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"bakeoff-{key}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"saved {path}")
    return 0


def run_only(prompt_id):
    prompts = {prompt["id"]: prompt for prompt in load_prompts()}
    if prompt_id not in prompts:
        print(f"error: no prompt {prompt_id!r}. The ids are: {', '.join(prompts)}", file=sys.stderr)
        return 2
    text, seconds = timed_send(prompts[prompt_id]["messages"])
    print(f"{prompt_id}  {seconds:.1f} s")
    print(text)
    return 0


def run_raw(file):
    """Post the file's text as it is, with no chat template. Independent of send()."""
    try:
        text = Path(file).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot read {file}: {exc.strerror}", file=sys.stderr)
        return 2
    body = {"prompt": text, "n_predict": MAX_TOKENS, "temperature": 0, "top_p": 1, "seed": 453}
    request = urllib.request.Request(
        f"{BASE_URL}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        reply = json.load(response)
    print(reply["content"])
    print(f"[stopped: {reply.get('stop_type', 'unknown')}]")
    return 0


def run_table():
    saved = {}
    for key in KEYS:
        path = WORK / f"bakeoff-{key}.jsonl"
        if path.is_file():
            lines = path.read_text(encoding="utf-8").splitlines()
            saved[key] = {row["prompt_id"]: row for row in map(json.loads, filter(None, lines))}
    if not saved:
        print("error: no saved answers in m3/work. Run the bake-off first: uv run python m3/starter/bakeoff.py <model-key>",
              file=sys.stderr)
        return 2
    for prompt in load_prompts():
        print(prompt["id"])
        for key, rows in saved.items():
            row = rows.get(prompt["id"])
            if row:
                print(f"  {key:<10}  {row['seconds']:.1f} s  {one_line(row['text'], 160)}")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description="Send the four fixed prompts to the served model.")
    parser.add_argument("model", nargs="?", help="model key: base, base-small or base-alt")
    parser.add_argument("--only", metavar="ID", help="send one prompt and print the full answer; save nothing")
    parser.add_argument("--raw", metavar="FILE", help="send a text file as it is, with no chat template")
    parser.add_argument("--table", action="store_true", help="show the saved answers of every model")
    args = parser.parse_args(argv)
    if not PROMPTS.is_dir():
        print("error: run this from the labs/ folder: cd labs, then run the command again", file=sys.stderr)
        return 2
    try:
        if args.table:
            return run_table()
        if not args.model:
            parser.error("give a model key, or use --table")
        problem = check_server(args.model)
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
        if args.raw:
            return run_raw(args.raw)
        if args.only:
            return run_only(args.only)
        return run_all(args.model)
    except NotImplementedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (KitError, urllib.error.URLError) as exc:
        print(f"error: {getattr(exc, 'reason', exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
