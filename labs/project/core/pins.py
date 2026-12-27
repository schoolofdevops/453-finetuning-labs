"""Reads labs/pins.json, the one place where versions and revisions are written."""
import json
import re
import shlex
import subprocess
from pathlib import Path

from . import KitError


def labs_root():
    """The labs/ folder (this file is labs/project/core/pins.py)."""
    return Path(__file__).resolve().parents[2]


def cache_dir():
    return labs_root() / ".cache"


def load_pins(path=None):
    path = Path(path) if path else labs_root() / "pins.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"pins file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise KitError(f"pins file is not valid JSON ({path}): {exc}") from None


def module_number(name):
    match = re.fullmatch(r"m(\d+)", name or "")
    if not match:
        raise KitError(f"unknown module {name!r}; write it like m2")
    return int(match.group(1))


def probe_tool(probe):
    """Run a probe command and return the first line it prints, or None when the tool is missing."""
    try:
        done = subprocess.run(shlex.split(probe), capture_output=True, text=True, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    for line in (done.stdout + "\n" + done.stderr).splitlines():
        if line.strip():
            return line.strip()
    return ""


def gigabytes(size_bytes):
    return f"{size_bytes / 1e9:.2f} GB"


def report(pins, module, probe=probe_tool):
    """Return (text, missing). `missing` names the tools that `module` needs and cannot find."""
    lines = [f"python {pins['python']}, seed {pins['seed']}"]
    missing = []
    for name, tool in pins.get("tools", {}).items():
        found = probe(tool["probe"])
        lines.append(f"tool {name}: pinned {tool['version']} (from {tool['from']})")
        if found is None:
            lines.append(f"  probe `{tool['probe']}`: not found on PATH")
            if module and module_number(tool["from"]) <= module_number(module):
                missing.append(name)
        else:
            lines.append(f"  probe `{tool['probe']}`: {found}")
    for key, model in pins.get("models", {}).items():
        gguf = model["gguf"]
        lines.append(f"model {key}: {model['repo']}")
        line = f"  revision {model['revision']}, licence {model['licence']}"
        if "parameters" in model:
            line += f", {model['parameters']:,} parameters"
        lines.append(line)
        lines.append(f"  file {gguf['file']}, {gguf['precision']}, {gigabytes(gguf['bytes'])}")
    dec, lim = pins["decoding"], pins["limits"]
    lines.append(f"decoding: temperature {dec['temperature']}, top_p {dec['top_p']}, max_new_tokens {dec['max_new_tokens']}")
    lines.append(f"limits: max_input_tokens {lim['max_input_tokens']}, context_tokens {lim['context_tokens']}")
    return "\n".join(lines), missing
