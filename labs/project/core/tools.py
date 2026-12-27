"""Read-only helper tools that run on a recorded snapshot of the evidence (module 10).

Generic: a task folder holds `tools/<file>.py` with a dict `TOOLS` of name -> function(items) -> text. `items` is the
snapshot: a list of {id, kind, text}, read from the bundle's evidence/ folder and nothing else. The kit, not the model,
runs the tools, so a run is deterministic. `source_problems` is the read-only rule, checked on the file's text.
"""
import ast
import importlib.util
import json
from pathlib import Path

from . import KitError

BANNED_IMPORTS = {"socket", "subprocess", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "os", "shutil",
                  "pathlib", "ctypes", "multiprocessing", "asyncio", "sqlite3", "importlib"}
BANNED_WORDS = ("reference", "teaching")
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__"}


def snapshot(bundle_dir):
    """The evidence items of a bundle as {id, kind, text}, in ID order. Reads only evidence/."""
    evidence = Path(bundle_dir) / "evidence"
    try:
        index = json.loads((evidence / "evidence.json").read_text(encoding="utf-8"))["items"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as exc:
        raise KitError(f"{bundle_dir} has no readable evidence/evidence.json ({type(exc).__name__})") from None
    items = [{"id": i["id"], "kind": i["kind"], "text": (evidence / i["path"]).read_text(encoding="utf-8")} for i in index]
    return sorted(items, key=lambda i: (len(i["id"]), i["id"]))


def source_problems(path):
    """Why a helper file breaks the read-only rule: sentences, empty when it is fine."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"{path} is not valid Python: {exc.msg} (line {exc.lineno})"]
    found = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for name in names:
            if name.split(".")[0] in BANNED_IMPORTS:
                found.append(f"imports {name}: a helper may not reach the network, a process or the file system")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            found.append(f"calls {node.func.id}(): a helper reads only the items it is given")
    lowered = text.lower()
    for word in BANNED_WORDS:
        if word in lowered:
            found.append(f"mentions '{word}': a helper may not read the {word} folder")
    return found


def load_tools(path):
    """The TOOLS dict of a helper file, loaded by path."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"no helper file at {path}")
    spec = importlib.util.spec_from_file_location(f"helpers_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # a learner's file: report, do not crash
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    loaded = getattr(module, "TOOLS", None)
    if not isinstance(loaded, dict) or not loaded:
        raise KitError(f"{path} has no TOOLS dict of name -> function")
    return loaded


def run(loaded, names, items):
    """{name: text} for the named tools on the snapshot, in the order given."""
    results = {}
    for name in names:
        if name not in loaded:
            raise KitError(f"unknown tool {name!r}; available: {', '.join(sorted(loaded))}")
        text = loaded[name](items)
        if not isinstance(text, str):
            raise KitError(f"tool {name!r} returned {type(text).__name__}, not text")
        results[name] = text
    return results


def format_results(results, max_chars):
    """The block that goes in the prompt: one header per tool, its text cut to max_chars."""
    parts = []
    for name, text in results.items():
        text = text if len(text) <= max_chars else text[:max_chars - 1].rstrip() + "…"
        parts.append(f"[tool {name}]\n{text}")
    return "\n\n".join(parts)
