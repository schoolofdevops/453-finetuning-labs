"""Training a LoRA adapter (module 12): the config, the weight count, record encoding, the loop, the log, the manifest.

Generic: nothing here imports PyTorch or knows the task. Every function that needs a GPU or a tokenizer takes a
`backend` object (see TorchBackend in gpu.py); tests pass a fake one.
"""
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from . import KitError
from . import gpu as gpu_mod
from .predict import new_run_id
from .schema import load_schema, validate

SCHEMA = "train-config/1"
STATE_FILE = "state.pt"          # optimiser, scaler, position and random generators of the latest checkpoint
CHECKPOINT_FILE = "checkpoint.json"

# Measured on a Tesla T4 (module 13 research, probes 2, 3 and 7). `pins.json` may override them under
# gpu.train.estimate; these are the values used when it does not.
T4_SECONDS_PER_STEP = 3.6
T4_SECONDS_PER_VALIDATION_RECORD = 1.15
T4_ADAPTER_MB_AT_RANK_16 = 70
T4_STATE_MB_AT_RANK_16 = 140
T4_CARD_NAME = "Tesla T4"


class TrainFailed(Exception):
    """The run started and failed (out of memory, a loss that is not a number). `ft train` exits 1."""


def _say(text):
    """One line to the screen, flushed, so it shows as it happens when stdout is a pipe or a notebook cell."""
    print(text, flush=True)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- the weight count ------------------------------------------------------------------------------------

def layers_from_pins(pins, key="base", target_modules=None):
    """The adapted layers as [{"name", "in", "out", "count"}]; `count` is how many blocks hold the layer."""
    block = pins.get("models", {}).get(key, {}).get("lora_layers")
    if not block:
        raise KitError(f"pins.json has no lora_layers for model {key!r}")
    layers = [{"name": p["name"], "in": p["in"], "out": p["out"], "count": block["blocks"]} for p in block["per_block"]]
    if target_modules is not None:
        known = {l["name"] for l in layers}
        unknown = [t for t in target_modules if t not in known]
        if unknown:
            raise KitError(f"target_modules names layers the model does not have: {', '.join(unknown)}; known: {', '.join(sorted(known))}")
        layers = [l for l in layers if l["name"] in target_modules]
    return layers


def trainable_weights(layers, r):
    """The kit's own count: for each layer, rank x (inputs + outputs), times the number of copies of the layer."""
    return sum(r * (layer["in"] + layer["out"]) * layer["count"] for layer in layers)


# --- the config ------------------------------------------------------------------------------------------

def read_config(path):
    path = Path(path)
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"config not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise KitError(f"{path} is not valid JSON: {exc.msg} at line {exc.lineno}") from None
    if not isinstance(cfg, dict):
        raise KitError(f"{path} must hold one JSON object")
    problems = validate(cfg, load_schema(SCHEMA))
    if problems:
        raise KitError(f"{path} is not a valid {SCHEMA} file: " + "; ".join(problems))
    if cfg["batch_size"] != 1:
        raise KitError(f"{path}: batch_size must be 1, the kit trains one record at a time. To imitate a larger batch, set "
                       "grad_accum (for example 8): the kit adds up the nudges of 8 records and applies them as one update")
    if ("val_records" in cfg) != ("eval_every" in cfg):
        raise KitError(f"{path}: val_records and eval_every go together. Set both to measure the validation loss during the run, "
                       "or remove both")
    if "val_limit" in cfg and "val_records" not in cfg:
        raise KitError(f"{path}: val_limit needs val_records. Add the validation records file, or remove val_limit")
    return cfg


def work_folder(cfg):
    return Path(cfg["out"]).parent


def _module_of(cfg):
    for part in Path(cfg["out"]).parts:
        if re.fullmatch(r"m\d+", part):
            return part
    return "m12"


# --- records ---------------------------------------------------------------------------------------------

def read_records(path, kind="diagnose"):
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise KitError(f"records file not found: {path}") from None
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KitError(f"{path} line {number} is not valid JSON: {exc.msg}") from None
        if isinstance(row, dict) and row.get("kind", kind) == kind:
            rows.append(row)
    if not rows:
        raise KitError(f"{path} holds no {kind} record")
    return rows


def labels(prompt_ids, answer_ids):
    """-100 (ignored by the loss) for every prompt token, the token ids for the answer."""
    return [-100] * len(prompt_ids) + list(answer_ids)


def encode_records(backend, tok, records, template_kwargs):
    out = []
    for record in records:
        prompt_ids, answer_ids = backend.encode_record(tok, record["messages"], template_kwargs)
        out.append({"record_id": record["record_id"], "prompt": prompt_ids, "answer": answer_ids})
    return out


def check_lengths(encoded, max_seq_len):
    for item in encoded:
        length = len(item["prompt"]) + len(item["answer"])
        if length > max_seq_len:
            raise KitError(f"{item['record_id']} is {length:,} tokens long, over max_seq_len {max_seq_len:,}. "
                           "Raise max_seq_len in the config (it needs more GPU memory) or remove the record")


def _model_pin(pins, cfg):
    try:
        return pins["models"][cfg["model"]]
    except KeyError:
        raise KitError(f"unknown model key {cfg['model']!r}; known: {', '.join(sorted(pins.get('models', {})))}") from None


def _compute_dtype(pins):
    return pins.get("gpu", {}).get("train", {}).get("compute_dtype", "float16")


def _prepare(backend, cfg, pins):
    """Records, the tokenizer and the encoded records; refuses a record over max_seq_len before any model loads."""
    model = _model_pin(pins, cfg)
    records = read_records(cfg["records"])
    tok = backend.load_tokenizer(model["repo"], model["revision"])
    encoded = encode_records(backend, tok, records, model.get("template_kwargs", {}))
    check_lengths(encoded, cfg["max_seq_len"])
    return model, records, tok, encoded


def _load_attached(backend, cfg, pins, model):
    handle = backend.load_train(model["repo"], model["revision"], cfg["load"], _compute_dtype(pins))
    return backend.attach_adapter(handle, cfg["adapter"], cfg["load"], cfg["gradient_checkpointing"])


# --- the schedule: steps, updates, validation passes, checkpoints ----------------------------------------

def _update_now(pending, accum, pos, n, step, steps, eval_steps):
    """Apply the gathered gradients after this record? Every `accum` records, at the end of an epoch, at a validation
    pass (so a checkpoint never holds half a group) and at the last step."""
    return pending == accum or pos == n or step == steps or step in eval_steps


def schedule(n, epochs, accum, max_steps=None, eval_every=None):
    """What a run will do, worked out without a GPU: steps, updates, validation passes, checkpoints, the steps of the passes."""
    steps = n * epochs if not max_steps else min(max_steps, n * epochs)
    eval_steps = []
    if eval_every:
        eval_steps = list(range(eval_every, steps + 1, eval_every))
        if steps not in eval_steps:
            eval_steps.append(steps)
    updates = pending = 0
    for step in range(1, steps + 1):
        pending += 1
        if _update_now(pending, accum, (step - 1) % n + 1, n, step, steps, set(eval_steps)):
            updates, pending = updates + 1, 0
    return {"steps": steps, "updates": updates, "eval_steps": eval_steps,
            "val_passes": 1 + len(eval_steps) if eval_every else 0, "checkpoints": len(eval_steps) if eval_every else 1}


def estimate_constants(pins):
    """Seconds per step, seconds per validation record, adapter MB and state MB at rank 16, and the card they were measured on."""
    given = pins.get("gpu", {}).get("train", {}).get("estimate", {})
    return {"seconds_per_step": given.get("seconds_per_step", T4_SECONDS_PER_STEP),
            "seconds_per_validation_record": given.get("seconds_per_validation_record", T4_SECONDS_PER_VALIDATION_RECORD),
            "adapter_mb": given.get("adapter_mb_at_rank_16", T4_ADAPTER_MB_AT_RANK_16),
            "state_mb": given.get("state_mb_at_rank_16", T4_STATE_MB_AT_RANK_16),
            "card": given.get("card", T4_CARD_NAME)}


def _count(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}es" if word.endswith("ss") else f"{n} {word}s"


def schedule_lines(cfg, pins, n_records, n_val, rank):
    """The run in numbers: steps and updates, passes, checkpoints, and minutes and disk estimated from measured constants."""
    if n_records is None:
        return ["steps, time and disk cannot be worked out here: the records file is not found. Put it where the config says and run --plan again"]
    validating = bool(cfg.get("val_records"))
    if validating and n_val is None:
        return ["steps, time and disk cannot be worked out here: the validation records file is not found. "
                "Put it where the config says and run --plan again"]
    accum = cfg["grad_accum"]
    plan = schedule(n_records, cfg["epochs"], accum, cfg.get("max_steps"), cfg["eval_every"] if validating else None)
    k = estimate_constants(pins)
    seconds = plan["steps"] * k["seconds_per_step"] + plan["val_passes"] * (n_val or 0) * k["seconds_per_validation_record"]
    adapter_mb, state_mb = k["adapter_mb"] * rank / 16, k["state_mb"] * rank / 16
    disk = plan["checkpoints"] * adapter_mb + (state_mb if validating else 0)
    grouped = f"one update every {accum} records, before each validation pass and at the end of an epoch" if validating \
        else f"one update every {accum} records and at the end of an epoch"
    every = "one update per record" if accum == 1 else grouped
    lines = [f"{plan['steps']} steps and {plan['updates']} updates ({every})"]
    if validating:
        lines.append(f"{_count(plan['val_passes'], 'validation pass')} (step 0, then every {cfg['eval_every']} steps and at the last step) "
                     f"over {n_val} validation records, {_count(plan['checkpoints'], 'checkpoint')}")
    else:
        lines.append(f"{_count(0, 'validation pass')}, {_count(plan['checkpoints'], 'checkpoint')} (the adapter at the end)")
    lines.append(f"estimate, measured on a {k['card']}: about {seconds / 60:.1f} minutes of training and validation, "
                 f"and {disk:,.0f} MB of disk" + (" (every adapter, and the optimiser state of the latest checkpoint)" if validating else ""))
    return lines


def _validation_rows(cfg):
    rows = read_records(cfg["val_records"])
    return rows[:cfg["val_limit"]] if cfg.get("val_limit") else rows


def _prepare_validation(backend, tok, cfg, model):
    """The encoded validation records (the first `val_limit` of them); refuses one over max_seq_len before any model loads."""
    encoded = encode_records(backend, tok, _validation_rows(cfg), model.get("template_kwargs", {}))
    check_lengths(encoded, cfg["max_seq_len"])
    return encoded


# --- --plan, --dry-run, --show-labels --------------------------------------------------------------------

def plan_lines(cfg, pins, count_fn, r=None):
    """The config in words and the adapter's weight count from `count_fn(layers, r)` (laptop, no GPU)."""
    rank = r or cfg["adapter"]["r"]
    adapter = cfg["adapter"]
    layers = layers_from_pins(pins, cfg["model"], adapter["target_modules"])
    count = count_fn(layers, rank)
    pin = _model_pin(pins, cfg)
    parts = (pin.get("parts") or {}).get("items")
    base = sum(i["parameters"] for i in parts) if parts else pin.get("parameters")
    total = base + count if base else None
    blocks = layers[0]["count"] if layers else 0
    try:
        records = len(read_records(cfg["records"]))
        records_text = f"{records} records from {cfg['records']}"
    except KitError:
        records = None
        records_text = f"records from {cfg['records']} (file not found here)"
    lines = [
        f"model {cfg['model']}, loaded as {cfg['load']}; adapter rank {rank}, alpha {adapter['alpha']}, dropout {adapter['dropout']}",
        f"{records_text}, {cfg['epochs']} epochs, learning rate {cfg['learning_rate']}, one record per step, seed {cfg['seed']}",
        f"gradient checkpointing {'on' if cfg['gradient_checkpointing'] else 'off'}, longest record allowed {cfg['max_seq_len']:,} tokens",
        f"adapted layers ({blocks} blocks, one adapter on each):",
        f"  {'layer':<12}{'inputs':>8}{'outputs':>9}{'weights per block':>19}",
    ]
    for layer in layers:
        lines.append(f"  {layer['name']:<12}{layer['in']:>8,}{layer['out']:>9,}{rank * (layer['in'] + layer['out']):>19,}")
    lines.append(f"trainable weights at rank {rank}: {count:,}")
    if total:
        lines.append(f"that is {100 * count / total:.2f} percent of the model's {total:,} weights (with the adapter)")
    n_val = None
    if cfg.get("val_records"):
        try:
            n_val = len(_validation_rows(cfg))
        except KitError:
            pass
    return lines + schedule_lines(cfg, pins, records, n_val, rank)


def dry_run(backend, cfg, pins, say=_say):
    """Load, attach the adapter and report. Trains nothing and writes nothing. Returns the exit code."""
    model, records, tok, encoded = _prepare(backend, cfg, pins)
    val_items = _prepare_validation(backend, tok, cfg, model) if cfg.get("val_records") else None
    handle = _load_attached(backend, cfg, pins, model)
    real, total = backend.parameter_counts(handle)
    layers = layers_from_pins(pins, cfg["model"], cfg["adapter"]["target_modules"])
    formula = trainable_weights(layers, cfg["adapter"]["r"])
    say(f"trainable weights counted by the library: {real:,} of {total:,} ({100 * real / total:.2f} percent)")
    if real == formula:
        say(f"the count equals the formula, rank x (inputs + outputs) over the adapted layers: {formula:,}")
    else:
        say(f"the count differs from the formula by {real - formula:+,} (formula {formula:,}). "
            "Check lora_layers in pins.json and target_modules in the config")
    prompt_tokens = sum(len(e["prompt"]) for e in encoded)
    answer_tokens = sum(len(e["answer"]) for e in encoded)
    say(f"{len(encoded)} records: {prompt_tokens:,} prompt tokens (ignored by the loss), {answer_tokens:,} answer tokens (counted)")
    say(f"{100 * answer_tokens / (prompt_tokens + answer_tokens):.1f} percent of the tokens count towards the loss")
    mem = backend.memory()
    say(f"memory after loading: {mem['allocated_gb']} GB allocated, {mem['reserved_gb']} GB reserved")
    for line in schedule_lines(cfg, pins, len(encoded), len(val_items) if val_items is not None else None, cfg["adapter"]["r"]):
        say(line)
    say("nothing was trained and nothing was written")
    return 0


def show_labels(backend, cfg, pins, record_id, say=print, context_tokens=12):
    """Which tokens of one record count towards the loss. Tokenizer only. Writes <work>/report/labels-<id>.json."""
    model = _model_pin(pins, cfg)
    records = read_records(cfg["records"])
    found = [r for r in records if r["record_id"] == record_id]
    if not found:
        raise KitError(f"{record_id} is not in {cfg['records']}; it holds: " + ", ".join(r["record_id"] for r in records[:5]) + " ...")
    tok = backend.load_tokenizer(model["repo"], model["revision"])
    prompt_ids, answer_ids = backend.encode_record(tok, found[0]["messages"], model.get("template_kwargs", {}))
    total = len(prompt_ids) + len(answer_ids)
    last_ignored = backend.decode(tok, prompt_ids[-context_tokens:])
    first_counted = backend.decode(tok, answer_ids[:context_tokens])
    doc = {"schema": "label-report/1", "record_id": record_id, "evidence": "measured", "total_tokens": total,
           "ignored_tokens": len(prompt_ids), "counted_tokens": len(answer_ids),
           "counted_percent": round(100 * len(answer_ids) / total, 2),
           "boundary": {"last_ignored": last_ignored, "first_counted": first_counted}}
    say(f"{record_id}: {total:,} tokens")
    say(f"  ignored by the loss (the prompt): {len(prompt_ids):,}")
    say(f"  counted by the loss (the answer): {len(answer_ids):,} ({doc['counted_percent']} percent)")
    say("  the last ignored tokens:  " + repr(last_ignored))
    say("  the first counted tokens: " + repr(first_counted))
    path = work_folder(cfg) / "report" / f"labels-{record_id}.json"
    _write(path, doc)
    say(f"wrote {path}")
    return doc


# --- the run ---------------------------------------------------------------------------------------------

def _dataset_name(path):
    return Path(path).stem


def _step_folders(out):
    """[(step, folder)] for every <out>/step-N folder, oldest first."""
    found = []
    for folder in Path(out).glob("step-*"):
        match = re.fullmatch(r"step-(\d+)", folder.name)
        if match and folder.is_dir():
            found.append((int(match.group(1)), folder))
    return sorted(found)


def find_resume(out, which):
    """The checkpoint folder to continue from: the one named, or the latest under `out` that still has its state."""
    out = Path(out)
    if which and which != "auto":
        folder = Path(which)
        if not (folder / STATE_FILE).is_file() or not (folder / CHECKPOINT_FILE).is_file():
            raise KitError(f"{folder} cannot be resumed: it holds no {STATE_FILE}. Only the latest checkpoint keeps its state. "
                           f"Name that one, or run again with --resume alone to take the latest under {out}")
        return folder
    with_state = [(step, folder) for step, folder in _step_folders(out) if (folder / STATE_FILE).is_file() and (folder / CHECKPOINT_FILE).is_file()]
    if not with_state:
        raise KitError(f"nothing to resume from in {out}: no step-N folder there holds a {STATE_FILE}. "
                       "Run without --resume to start a new run, or copy the latest checkpoint folder back into that folder")
    return with_state[-1][1]


def _read_checkpoint(folder):
    try:
        return json.loads((Path(folder) / CHECKPOINT_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise KitError(f"{folder} has no readable {CHECKPOINT_FILE}. Resume from a checkpoint folder this kit wrote") from None


def _checkpoint_entry(folder):
    doc = _read_checkpoint(folder)
    entry = {"step": doc["step"], "path": str(folder), "train_loss": doc.get("train_loss"), "val_loss": doc.get("val_loss")}
    if doc.get("adapter_sha256"):
        entry["adapter_sha256"] = doc["adapter_sha256"]
    return entry


class _Log:
    """The train log. With checkpoints it is written line by line, so a run that stops half way leaves its log behind."""

    def __init__(self, path, live, run_id=None):
        self.path, self.live, self.lines, self.run_id = Path(path), live, [], run_id

    def add(self, entry):
        self.lines.append(entry)
        if self.live:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")

    def finish(self):
        if not self.live:
            _write_log(self.path, self.lines)


def _nan_failure(step, what, kept, log=None):
    """The failure for a loss that is not a number. With a live log, the log ends with a `stop` line naming the step."""
    if log is not None:
        log.add({"schema": "train-log/1", "run_id": log.run_id, "kind": "stop", "step": step, "reason": f"the {what} is not a number"})
    return TrainFailed(f"the {what} at step {step} is not a number. The learning rate is the first thing to lower: set a smaller "
                       f"learning_rate in the config and train again. {kept}")


def run_training(backend, cfg, pins, say=_say, clock=time.monotonic, now=None, resume=None):
    """Train, then write the adapter, the log and the manifest.

    Without val_records this writes nothing when the run fails (module 12). With val_records the log is written as the run
    goes and every checkpoint stays on disk when it fails. `resume` is "auto" (the latest checkpoint under cfg["out"]) or a
    checkpoint folder.
    """
    out = Path(cfg["out"])
    validating = bool(cfg.get("val_records"))
    resume_dir = find_resume(out, resume) if resume else None
    prior = []
    if resume_dir:
        saved_meta = _read_checkpoint(resume_dir)
        if saved_meta.get("records_sha256") != _sha256_file(cfg["records"]):
            raise KitError(f"the records in {cfg['records']} are not the ones {resume_dir} was trained on. "
                           "Put the original records file back, or start a new run without --resume")
        prior = [_checkpoint_entry(f) for step, f in _step_folders(out) if step <= saved_meta["step"] and (f / CHECKPOINT_FILE).is_file()]
    elif validating and _step_folders(out):
        raise KitError(f"{out} already holds checkpoints ({', '.join(f.name for _, f in _step_folders(out))}). "
                       "Continue that run with --resume, or set a different out folder in the config for a new run")
    model, records, tok, encoded = _prepare(backend, cfg, pins)
    val_items = _prepare_validation(backend, tok, cfg, model) if validating else None
    n, accum = len(encoded), cfg["grad_accum"]
    plan = schedule(n, cfg["epochs"], accum, cfg.get("max_steps"), cfg["eval_every"] if validating else None)
    total, eval_steps = plan["steps"], set(plan["eval_steps"])
    if resume_dir and saved_meta["step"] >= total:
        raise KitError(f"{resume_dir} is already the last step of this config ({total} steps). There is nothing left to train. "
                       "Raise epochs or max_steps in the config to go further")
    handle = _load_attached(backend, cfg, pins, model)
    trainable, total_params = backend.parameter_counts(handle)
    moment = now or datetime.now(timezone.utc)
    run_id = new_run_id(moment)
    trainer = backend.make_trainer(handle, cfg["learning_rate"], cfg["seed"])
    work = work_folder(cfg)
    log = _Log(work / "train-logs" / f"{run_id}.jsonl", live=validating, run_id=run_id)
    kept = ("Checkpoints saved earlier are still in " + str(out) + ", and the training log is kept." if validating
            else "No adapter and no manifest were written.")
    records_sha = _sha256_file(cfg["records"])
    step, epoch0, order0, pos0, window, losses0, updates = 0, 1, None, 0, [], [], 0
    if resume_dir:
        backend.restore_adapter(handle, resume_dir)
        saved = trainer.load_state(resume_dir)
        step, epoch0, order0, pos0 = saved["step"], saved["epoch"], saved["order"], saved["pos"]
        window, losses0, updates = list(saved["window"]), list(saved["losses"]), saved["updates"]
        say(f"resuming from {resume_dir}: step {step}, epoch {epoch0}, record {pos0 + 1} of {n}")
    backend.reset_peak()
    started = clock()
    checkpoints = list(prior)

    def validation_pass(at_step, epoch, train_loss):
        began = clock()
        try:
            val_loss = trainer.validation_loss(val_items)
        except gpu_mod.OutOfMemory:
            card = backend.device()["memory_gb"]
            raise TrainFailed(f"the GPU ran out of memory during the validation pass at step {at_step}. Peak allocated: "
                              f"{backend.peak_allocated_gb():.1f} GB of {card} GB on the card. Set val_limit in the config to use "
                              f"fewer validation records, or lower max_seq_len. {kept}") from None
        if not math.isfinite(val_loss):
            raise _nan_failure(at_step, "validation loss", kept, log if validating else None)
        seconds = round(clock() - began, 1)
        entry = {"schema": "train-log/1", "run_id": run_id, "kind": "val", "step": at_step, "epoch": epoch,
                 "train_loss": None if train_loss is None else round(train_loss, 5), "val_loss": round(val_loss, 5), "seconds": seconds}
        log.add(entry)
        if train_loss is None:
            say(f"step {at_step}: validation loss {val_loss:.4f}, {seconds} s")
        else:
            say(f"step {at_step}: train loss {train_loss:.4f}, validation loss {val_loss:.4f}, {seconds} s")
        return val_loss

    if validating and not resume_dir:
        validation_pass(0, 1, None)
    epoch_means, done = [], False
    pending = 0
    for epoch in range(epoch0, cfg["epochs"] + 1):
        if epoch == epoch0 and order0 is not None:
            order, start, losses = order0, pos0, list(losses0)
        else:
            order, start, losses = trainer.permutation(n), 0, []
        for pos in range(start, n):
            item = encoded[order[pos]]
            began = clock()
            pending += 1
            flush = _update_now(pending, accum, pos + 1, n, step + 1, total, eval_steps)
            try:
                loss = trainer.step(item["prompt"], item["answer"], scale=1.0 / accum, update=flush)
            except gpu_mod.OutOfMemory:
                card = backend.device()["memory_gb"]
                raise TrainFailed(
                    f"the GPU ran out of memory at step {step + 1} (record {item['record_id']}). "
                    f"Peak allocated: {backend.peak_allocated_gb():.1f} GB of {card} GB on the card. "
                    f'To fit, set "gradient_checkpointing": true in the config and run it again. {kept}') from None
            step += 1
            if flush:
                pending, updates = 0, updates + 1
            if not math.isfinite(loss):
                raise _nan_failure(step, "loss", kept, log if validating else None)
            seconds = round(clock() - began, 2)
            losses.append(loss)
            window.append(loss)
            log.add({"schema": "train-log/1", "run_id": run_id, "kind": "step", "step": step, "epoch": epoch,
                     "record_id": item["record_id"], "tokens": len(item["prompt"]) + len(item["answer"]),
                     "loss": round(loss, 5), "seconds": seconds})
            if step <= 3:
                say(f"step {step} (epoch {epoch}, {item['record_id']}): loss {loss:.4f}, {seconds} s, "
                    f"peak {backend.peak_allocated_gb():.1f} GB")
            if step in eval_steps:
                train_loss, window = sum(window) / len(window), []
                val_loss = validation_pass(step, epoch, train_loss)
                extra = {"step": step, "epoch": epoch, "order": list(order), "pos": pos + 1, "window": [], "losses": list(losses),
                         "updates": updates}
                checkpoints.append(_save_checkpoint(backend, handle, trainer, out, step, train_loss, val_loss, extra, records_sha))
                say(f"checkpoint: {checkpoints[-1]['path']}")
            if step >= total:
                done = True
                break
        mean, worst = sum(losses) / len(losses), max(losses)
        epoch_means.append(mean)
        elapsed, peak = round(clock() - started, 1), round(backend.peak_allocated_gb(), 3)
        log.add({"schema": "train-log/1", "run_id": run_id, "kind": "epoch", "epoch": epoch, "mean_loss": round(mean, 5),
                 "max_loss": round(worst, 5), "elapsed_s": elapsed, "peak_memory_gb": peak})
        say(f"epoch {epoch} of {cfg['epochs']}: mean loss {mean:.4f}, max {worst:.4f}, {elapsed} s, peak {peak:.1f} GB")
        if done:
            break
    wall = round(clock() - started, 1)
    peak = round(backend.peak_allocated_gb(), 3)

    if validating:
        adapter_dir = Path(checkpoints[-1]["path"])
    else:
        backend.save_adapter(handle, out)
        adapter_dir = out
    adapter_sha = _sha256_file(adapter_dir / "adapter_model.safetensors")
    log.finish()
    stats = {"trainable": trainable, "total": total_params, "final_loss": epoch_means[-1], "wall_s": wall, "peak_gb": peak,
             "adapter_sha256": adapter_sha, "updates": updates}
    if validating:
        stats["checkpoints"] = checkpoints
        stats["validation"] = {"dataset": _dataset_name(cfg["val_records"]), "records": len(val_items),
                               "sha256": _sha256_file(cfg["val_records"])}
    if resume_dir:
        stats["resumed_from"] = {"step": saved_meta["step"], "path": str(resume_dir)}
    manifest = build_manifest(cfg, pins, model, records, run_id, step, trainer_stats=stats, backend=backend)
    manifest_path = work / "runs" / f"{run_id}.json"
    _write(manifest_path, manifest)
    counted = f"{step} steps" + (f" and {updates} updates" if accum > 1 else "")
    say(f"{counted} in {wall / 60:.1f} minutes, peak {peak:.1f} GB of GPU memory")
    say(f"adapter: {adapter_dir} (sha256 {adapter_sha[:12]}...)")
    say(f"manifest: {manifest_path}")
    return {"run_id": run_id, "steps": step, "updates": updates, "wall_s": wall, "peak_memory_gb": peak, "adapter": str(adapter_dir),
            "manifest": str(manifest_path), "adapter_sha256": adapter_sha, "checkpoints": [c["path"] for c in checkpoints]}


def _save_checkpoint(backend, handle, trainer, out, step, train_loss, val_loss, extra, records_sha):
    """The adapter and the state in <out>/step-N, and a small checkpoint.json. Older folders lose their state, keep their adapter."""
    folder = Path(out) / f"step-{step}"
    backend.save_adapter(handle, folder)
    trainer.save_state(folder, {**extra, "records_sha256": records_sha})
    entry = {"step": step, "path": str(folder), "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
             "adapter_sha256": _sha256_file(folder / "adapter_model.safetensors")}
    _write(folder / CHECKPOINT_FILE, {"schema": "checkpoint/1", **{k: v for k, v in entry.items() if k != "path"}, "records_sha256": records_sha})
    for _, other in _step_folders(out):
        if other != folder:
            (other / STATE_FILE).unlink(missing_ok=True)
    return entry


def _write_log(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(l) + "\n" for l in lines), encoding="utf-8")


def build_manifest(cfg, pins, model, records, run_id, steps, trainer_stats, backend):
    adapter = cfg["adapter"]
    splits = {r.get("split") for r in records}
    prompts = {(r.get("meta") or {}).get("prompt_id") for r in records} - {None}
    versions = backend.versions()
    train = {"method": "lora", "load": cfg["load"], "r": adapter["r"], "alpha": adapter["alpha"], "dropout": adapter["dropout"],
             "target_modules": adapter["target_modules"], "epochs": cfg["epochs"], "learning_rate": cfg["learning_rate"],
             "batch_size": cfg["batch_size"], "grad_accum": cfg["grad_accum"], "max_seq_len": cfg["max_seq_len"],
             "steps": steps, "updates": trainer_stats.get("updates", steps),
             "checkpoints": trainer_stats.get("checkpoints")
             or [{"step": steps, "path": cfg["out"], "train_loss": round(trainer_stats["final_loss"], 5), "val_loss": None}],
             "gradient_checkpointing": cfg["gradient_checkpointing"], "compute_dtype": _compute_dtype(pins),
             "trainable_parameters": trainer_stats["trainable"], "total_parameters": trainer_stats["total"],
             "records": len(records)}
    if "resumed_from" in trainer_stats:
        train["resumed_from"] = trainer_stats["resumed_from"]
    dataset = {"dataset": _dataset_name(cfg["records"]), "split": splits.pop() if len(splits) == 1 else "mixed",
               "records": len(records), "sha256": _sha256_file(cfg["records"])}
    if "validation" in trainer_stats:
        dataset["validation"] = trainer_stats["validation"]
    return {"schema": "run/1", "run_id": run_id, "kind": "train", "module": _module_of(cfg), "evidence": "measured",
            "system": None,
            "model": {"key": cfg["model"], "repo": model["repo"], "revision": model["revision"],
                      "adapter_sha256": trainer_stats["adapter_sha256"], "precision": cfg["load"],
                      "runtime": f"transformers {versions.get('transformers')}"},
            "dataset": dataset,
            "prompt": {"id": prompts.pop() if len(prompts) == 1 else None},
            "decoding": None, "limits": None, "template": {"source": "tokenizer", "sha256": None},
            "retrieval": None, "tools": [], "device": backend.device(),
            "timing": {"wall_s": trainer_stats["wall_s"], "per_answer_s": None, "peak_memory_gb": trainer_stats["peak_gb"]},
            "config": cfg, "train": train}


def adapter_sha256(folder):
    path = Path(folder) / "adapter_model.safetensors"
    if not path.is_file():
        raise KitError(f"no adapter_model.safetensors in {folder}. Train one first: ft train --config ...")
    return _sha256_file(path)


# --- the adapter check -----------------------------------------------------------------------------------

def adapter_check(backend, pins, adapter_dir, bundle_id, messages, judge, key="base"):
    """Base answer, adapter on, adapter off, in one process. `judge(text) -> {verdict, cause_code, valid}`."""
    model = pins["models"][key]
    kwargs, decoding = model.get("template_kwargs", {}), pins["decoding"]
    sha = adapter_sha256(adapter_dir)
    handle = backend.load_train(model["repo"], model["revision"], "nf4", _compute_dtype(pins))
    base = backend.generate(handle, messages, kwargs, decoding)["text"]
    handle = backend.load_adapter(handle, adapter_dir)
    on = backend.generate(handle, messages, kwargs, decoding)["text"]
    off = backend.generate_adapter_off(handle, messages, kwargs, decoding)["text"]
    return {"schema": "adapter-check/1", "evidence": "measured", "bundle_id": bundle_id, "adapter_sha256": sha,
            "device": backend.device(),
            "base": {"text": base, **judge(base)}, "adapter_on": {"text": on, **judge(on)}, "adapter_off": {"text": off, **judge(off)},
            "off_equals_base": off == base, "on_differs_from_base": on != base, "created": _now()}


def adapter_check_lines(doc):
    lines = [f"incident {doc['bundle_id']}, adapter sha256 {doc['adapter_sha256'][:12]}..."]
    for label, key in (("base model", "base"), ("adapter on", "adapter_on"), ("adapter off", "adapter_off")):
        a = doc[key]
        lines.append(f"{label:<12} verdict {a['verdict']}, cause {a['cause_code']}{'' if a['valid'] else ' (not a valid answer)'}")
    lines.append(f"adapter off equals the base answer, text for text: {'yes' if doc['off_equals_base'] else 'no'}")
    lines.append(f"adapter on differs from the base answer: {'yes' if doc['on_differs_from_base'] else 'no'}")
    return lines


# --- the report ------------------------------------------------------------------------------------------

def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _first(paths):
    return sorted(paths)[-1] if paths else None


def _score_block(path, bundle_answer):
    scores = _read(path)
    pred = Path(path).parent.parent / "predictions" / (Path(path).stem + ".jsonl")
    same = 0
    if pred.is_file():
        for line in pred.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            reference = bundle_answer(row["record_id"].split(".")[0])
            if row.get("output") is not None and reference is not None and row["output"] == reference:
                same += 1
    metrics = scores.get("metrics", {})
    return {"file": Path(path).name, "n": scores.get("n", 0), "joint_accuracy": metrics.get("joint_accuracy"),
            "valid_rate": metrics.get("valid_rate"), "abstention_rate": metrics.get("abstention_rate"),
            "healthy_false_positive_rate": metrics.get("healthy_false_positive_rate"), "word_for_word": same}


def build_report(work, bundle_answer):
    """Seen beside unseen. `bundle_answer(bundle_id)` returns the reference answer object, or None."""
    work = Path(work)
    runs_files = sorted((work / "runs").glob("*.json")) if (work / "runs").is_dir() else []
    runs = []
    evidence = "measured"
    for path in runs_files:
        doc = _read(path)
        if doc.get("evidence") == "supplied":
            evidence = "supplied"
        if doc.get("kind") != "train":
            continue
        t = doc["train"]
        log_path = work / "train-logs" / f"{doc['run_id']}.jsonl"
        means = []
        if log_path.is_file():
            means = [json.loads(l)["mean_loss"] for l in log_path.read_text(encoding="utf-8").splitlines()
                     if l.strip() and json.loads(l).get("kind") == "epoch"]
        runs.append({"run_id": doc["run_id"], "load": t["load"], "r": t["r"], "trainable_parameters": t.get("trainable_parameters"),
                     "steps": t["steps"], "first_epoch_mean_loss": means[0] if means else None,
                     "last_epoch_mean_loss": means[-1] if means else None, "wall_s": doc["timing"]["wall_s"],
                     "peak_memory_gb": doc["timing"]["peak_memory_gb"]})
    seen = _first(list((work / "scores").glob("F0-train*.json"))) if (work / "scores").is_dir() else None
    unseen = _first(list((work / "scores").glob("F0-val*.json"))) if (work / "scores").is_dir() else None
    missing = []
    if not runs:
        missing.append(f"a training run manifest in {work / 'runs'}")
    if not seen:
        missing.append(f"scores/F0-train*.json in {work} (run ft eval on the F0 predictions for the training incidents)")
    if not unseen:
        missing.append(f"scores/F0-val*.json in {work} (run ft eval on the F0 predictions for the validation incidents)")
    if missing:
        raise KitError("the report needs files that are not there: " + "; ".join(missing))
    return {"schema": "adapter-report/1", "evidence": evidence, "runs": runs,
            "seen": _score_block(seen, bundle_answer), "unseen": _score_block(unseen, bundle_answer), "created": _now()}


def _pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def report_lines(doc):
    lines = [f"evidence: {doc['evidence']}", f"{'run':<22}{'load':<6}{'rank':>5}{'trainable':>12}{'steps':>7}{'first loss':>12}{'last loss':>11}{'wall s':>9}{'peak GB':>9}"]
    for r in doc["runs"]:
        first = "n/a" if r["first_epoch_mean_loss"] is None else f"{r['first_epoch_mean_loss']:.4f}"
        last = "n/a" if r["last_epoch_mean_loss"] is None else f"{r['last_epoch_mean_loss']:.4f}"
        trainable = "n/a" if r["trainable_parameters"] is None else f"{r['trainable_parameters']:,}"
        lines.append(f"{r['run_id']:<22}{r['load']:<6}{r['r']:>5}{trainable:>12}{r['steps']:>7}{first:>12}{last:>11}{r['wall_s']!s:>9}{r['peak_memory_gb']!s:>9}")
    lines.append(f"{'':<10}{'incidents':>10}{'joint accuracy':>16}{'valid':>8}{'abstention':>12}{'healthy false pos.':>20}{'word for word':>15}")
    for label, key in (("seen", "seen"), ("unseen", "unseen")):
        b = doc[key]
        lines.append(f"{label:<10}{b['n']:>10}{_pct(b['joint_accuracy']):>16}{_pct(b['valid_rate']):>8}{_pct(b['abstention_rate']):>12}"
                     f"{_pct(b['healthy_false_positive_rate']):>20}{str(b['word_for_word']) + ' of ' + str(b['n']):>15}")
    return lines
