"""Runs one system over incident bundles and writes what the scorer reads (contract sections 5.6, 5.7, 7.1).

Generic: the system prompt text, the model call (`ask`) and the answer check (`validate`) are passed in, so nothing
here knows the task or needs a server in a test. Nothing repairs a model's output: text that is not a JSON object
that passes the check is a prediction with `valid: false`.
"""
import hashlib
import json
import secrets
import time
from pathlib import Path

from . import KitError
from .bundle import render


def new_run_id(moment, token=None):
    return f"{moment:%Y%m%dT%H%M%S}-{token or secrets.token_hex(2)}"


def records_sha256(record_ids):
    return hashlib.sha256("".join(f"{r}\n" for r in record_ids).encode("utf-8")).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _judge(raw, evidence_ids, validate):
    """Return (answer or None, reason or None). The raw text is parsed as it is."""
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"the reply is not JSON ({exc.msg}, character {exc.pos})"
    if not isinstance(answer, dict):
        return None, "the reply is JSON but not an object"
    problems = validate(answer, evidence_ids)
    if problems:
        return None, "; ".join(problems)
    return answer, None


def build_messages(folder, system_text, extra=""):
    """The system and user messages `ft predict` sends for one bundle folder (`extra` follows the evidence)."""
    user = render(folder)
    if extra:
        user = f"{user}\n\n{extra}"
    return [{"role": "system", "content": system_text}, {"role": "user", "content": user}]


def predict_one(bundle_dir, system_text, ask, validate, *, run_id, system, clock=time.monotonic, context=None):
    """One prediction/1 line for one bundle. `ask(messages) -> text`; `validate(answer, evidence_ids) -> [problems]`.

    `context(folder) -> text` is optional: passages and helper results, placed after the evidence (contract 12.4)."""
    folder = Path(bundle_dir)
    messages = build_messages(folder, system_text, context(folder) if context else "")
    index = json.loads((folder / "evidence" / "evidence.json").read_text(encoding="utf-8"))["items"]
    started = clock()
    raw = ask(messages)
    latency_ms = int(round((clock() - started) * 1000))
    answer, reason = _judge(raw, {item["id"] for item in index}, validate)
    return {"schema": "prediction/1", "run_id": run_id, "record_id": f"{folder.name}.diagnose", "system": system,
            "kind": "diagnose", "raw": raw, "output": answer, "valid": answer is not None, "invalid_reason": reason,
            "latency_ms": latency_ms, "tokens_in": None, "tokens_out": None}


def run_all(bundle_dirs, system_text, ask, validate, *, run_id, system, clock=time.monotonic, progress=None, context=None):
    bundle_dirs = list(bundle_dirs)
    if not bundle_dirs:
        raise KitError("no incident to run: the split holds no bundle")
    lines = []
    for number, folder in enumerate(bundle_dirs, 1):
        line = predict_one(folder, system_text, ask, validate, run_id=run_id, system=system, clock=clock, context=context)
        lines.append(line)
        if progress:
            progress(number, len(bundle_dirs), line)
    return lines


def manifest(*, run_id, module, system, model, split, record_ids, prompt, decoding, limits, template, device,
             wall_s, per_answer_s, dataset=None, retrieval=None, tools=None):
    """A run/1 document of kind predict. Two systems are comparable when everything but `prompt` is equal (12.7)."""
    return {"schema": "run/1", "run_id": run_id, "kind": "predict", "module": module, "evidence": "measured",
            "system": system, "model": model,
            "dataset": {"dataset": dataset, "split": split, "records": len(record_ids),
                        "records_sha256": records_sha256(record_ids)},
            "prompt": prompt, "decoding": decoding, "limits": limits, "template": template,
            "retrieval": retrieval, "tools": tools or [], "device": device,
            "timing": {"wall_s": wall_s, "per_answer_s": per_answer_s, "peak_memory_gb": None}, "train": None}
