"""`ft adapter prompts`: the same everyday prompts answered with the adapter off and on, kept side by side (module 14).

It measures nothing and asserts nothing: it keeps both answers so a person can read them. Needs a backend, like the adapter check.
"""
import json
import time
from pathlib import Path

from . import KitError
from . import train as train_mod
from .predict import new_run_id, sha256_text

MAX_NEW_TOKENS = 200


def read_prompts(path):
    """The prompts of a JSONL file as [{"id", "prompt"}]. A line that is not {"id": ..., "prompt": ...} is a setup error."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError):
        raise KitError(f"no such prompts file: {path}. Write one JSON object per line, like {{\"id\": \"greet\", \"prompt\": \"Say hello.\"}}") from None
    items, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KitError(f"{path} line {number} is not valid JSON: {exc.msg}") from None
        if not isinstance(value, dict):
            raise KitError(f"{path} line {number} is not a JSON object. Each line needs an id and a prompt")
        for key in ("id", "prompt"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                raise KitError(f"{path} line {number} has no {key}. Each line needs an id and a prompt, both text")
        if value["id"] in seen:
            raise KitError(f"{path} line {number}: the id {value['id']} is used twice. Give each prompt its own id")
        seen.add(value["id"])
        items.append({"id": value["id"], "prompt": value["prompt"]})
    if not items:
        raise KitError(f"{path} has no prompts. Write one JSON object per line, with an id and a prompt")
    return items


def compare(backend, pins, adapter_dir, items, key="base"):
    """Answer every prompt with the adapter off, then on. Returns the adapter-prompts/1 items and the decoding used."""
    model = pins["models"][key]
    kwargs = model.get("template_kwargs", {})
    decoding = {**pins["decoding"], "max_new_tokens": MAX_NEW_TOKENS}
    handle = backend.load_train(model["repo"], model["revision"], "nf4", train_mod._compute_dtype(pins))
    handle = backend.load_adapter(handle, adapter_dir)
    backend.reset_peak()
    rows = []
    for item in items:
        messages = [{"role": "user", "content": item["prompt"]}]
        base = backend.generate_adapter_off(handle, messages, kwargs, decoding)["text"]
        adapter = backend.generate(handle, messages, kwargs, decoding)["text"]
        rows.append({"id": item["id"], "prompt": item["prompt"], "base": base, "adapter": adapter, "same": base == adapter})
    return rows, decoding


def run(backend, pins, adapter_dir, prompts_path, out_dir, now, key="base"):
    """Write the report and the run manifest. Returns (report doc, report path)."""
    items = read_prompts(prompts_path)
    sha = train_mod.adapter_sha256(adapter_dir)
    run_id = new_run_id(now)
    started = time.monotonic()
    rows, decoding = compare(backend, pins, adapter_dir, items, key)
    wall = round(time.monotonic() - started, 1)
    doc = {"schema": "adapter-prompts/1", "run_id": run_id, "adapter_sha256": sha, "evidence": "measured", "items": rows}
    model = pins["models"][key]
    manifest = {"schema": "run/1", "run_id": run_id, "kind": "adapter-prompts", "evidence": "measured", "system": None,
                "model": {"key": key, "repo": model["repo"], "revision": model["revision"], "adapter_sha256": sha, "precision": "nf4",
                          "runtime": f"transformers {backend.versions().get('transformers')}"},
                "dataset": {"dataset": Path(prompts_path).name, "split": None, "records": len(rows),
                            "sha256": sha256_text(Path(prompts_path).read_text(encoding="utf-8"))},
                "prompt": {"id": None}, "decoding": decoding, "device": backend.device(),
                "timing": {"wall_s": wall, "per_answer_s": round(wall / len(rows), 1), "peak_memory_gb": round(backend.peak_allocated_gb(), 3)}}
    out = Path(out_dir)
    (out / "report").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    path = out / "report" / f"adapter-prompts-{run_id}.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    (out / "runs" / f"{run_id}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return doc, path


def lines(doc, path):
    width = max(len(i["id"]) for i in doc["items"])
    out = [f"{i['id'].ljust(width)}  {'same text' if i['same'] else 'different text'}" for i in doc["items"]]
    same = sum(1 for i in doc["items"] if i["same"])
    out.append(f"{same} of {len(doc['items'])} answers are the same text with the adapter off and on")
    out.append("read both answers in the file: this command does not judge them")
    out.append(f"wrote {path}")
    return out
