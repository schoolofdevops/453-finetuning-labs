"""GPU helpers: the memory estimate, the loader for bf16 and nf4, memory readings, one answer, the session report.

PyTorch and Transformers are imported only inside TorchBackend, so the laptop (which has neither) can import this
module and run `ft gpu estimate`. Every function that touches a GPU takes a `backend` object; tests pass a fake one.
GB means 1e9 bytes everywhere.
"""
import contextlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import KitError

DEFAULT_BITS = {"bf16": 16, "nf4": 4}
TOLERANCE_PERCENT = 15.0
SUPPLIED_FILE = "m11/supplied/gpu-session.json"


class OutOfMemory(Exception):
    """The card ran out of memory during a training step. `ft train` turns it into a plain message and exit 1."""


def estimate_gb(parts, precision, bits=None):
    """Bytes the weights take at `precision`, in GB: parameters x bits / 8 / 1e9, summed over the parts.

    Under nf4 a part marked `quantised: false` stays at 16 bits."""
    bits = bits or DEFAULT_BITS
    if precision not in bits:
        raise KitError(f"unknown precision {precision!r}; use one of: {', '.join(sorted(bits))}")
    total = 0
    for part in parts:
        width = bits[precision]
        if precision == "nf4" and not part.get("quantised", True):
            width = bits["bf16"]
        total += part["parameters"] * width / 8
    return total / 1e9


def _model(pins, key):
    try:
        return pins["models"][key]
    except KeyError:
        raise KitError(f"unknown model key {key!r}; known: {', '.join(sorted(pins.get('models', {})))}") from None


def parts_from_pins(pins, key):
    block = _model(pins, key).get("parts")
    if not block or not block.get("items"):
        raise KitError(f"pins.json has no parts for model {key!r}")
    return block["items"]


def bits_from_pins(pins):
    return pins.get("gpu", {}).get("bits", DEFAULT_BITS)


def parts_table(pins, key):
    """Lines of the parts table, ending with the total."""
    block = _model(pins, key).get("parts") or {}
    items = parts_from_pins(pins, key)
    lines = [f"{'part':<20} {'parameters':>15}  quantised"]
    for p in items:
        lines.append(f"{p['name']:<20} {p['parameters']:>15,}  {'yes' if p['quantised'] else 'no'}")
    lines.append(f"{'total':<20} {sum(p['parameters'] for p in items):>15,}")
    lines.append(f"evidence: {block.get('evidence', 'unknown')}")
    return lines


def read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise KitError(f"{path} is not valid JSON: {exc.msg} at line {exc.lineno}") from None


def read_lock(path):
    """[(name, version)] from a requirements lock; comments and blank lines are skipped."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, version = line.partition("==")
        out.append((name.strip(), version.strip()))
    return out


def _round(value, digits=3):
    return None if value is None else round(value, digits)


def check(backend, lock):
    """What `ft gpu check` prints. code: 0 GPU and locked versions, 1 a version differs, 2 no CUDA GPU."""
    if not backend.available():
        return {"code": 2, "device": None, "memory": None, "python": sys.version.split()[0], "packages": []}
    packages = []
    for name, locked in lock:
        installed = backend.installed_version(name)
        packages.append({"name": name, "locked": locked, "installed": installed, "ok": installed == locked})
    code = 0 if all(p["ok"] for p in packages) else 1
    return {"code": code, "device": backend.device(), "memory": backend.memory(),
            "python": backend.versions().get("python"), "packages": packages}


def load_model(backend, pins, key, precision):
    """Load the pinned model. Returns (handle, loads[] entry)."""
    if precision not in ("bf16", "nf4"):
        raise KitError(f"unknown precision {precision!r}; use bf16 or nf4")
    model = _model(pins, key)
    quant = pins.get("gpu", {}).get("quantisation", {"type": "nf4", "double": True, "compute_dtype": "bfloat16"})
    before = backend.memory()
    backend.reset_peak()
    started = time.monotonic()
    handle = backend.load(model["repo"], model["revision"], precision, quant if precision == "nf4" else None)
    load_s = time.monotonic() - started
    after = backend.memory()
    return handle, {
        "precision": precision, "load_s": _round(load_s, 1),
        "before": {k: before[k] for k in ("allocated_gb", "reserved_gb", "card_used_mib")},
        "after": {k: after[k] for k in ("allocated_gb", "reserved_gb", "card_used_mib")},
        "peak_allocated_gb": _round(backend.peak_allocated_gb()),
        "footprint_gb": _round(getattr(handle, "footprint_gb", None)),
    }


def generate(backend, handle, messages, pins, key, clock=time.monotonic):
    """One greedy answer through the chat template. Returns text, token counts, seconds, tokens per second."""
    model = _model(pins, key)
    start = clock()
    out = backend.generate(handle, messages, model.get("template_kwargs", {}), pins["decoding"])
    seconds = clock() - start
    return {**out, "seconds": round(seconds, 2), "tokens_per_s": round(out["tokens_out"] / seconds, 1) if seconds > 0 else None}


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session(path, backend, pins, key, module):
    path = Path(path)
    if path.is_file():
        return read_json(path)
    model = _model(pins, key)
    return {"schema": "gpu-session/1", "module": module, "evidence": "measured",
            "model": {"key": key, "repo": model["repo"], "revision": model["revision"]},
            "device": backend.device(), "versions": backend.versions(), "loads": [], "answers": [], "created": _now()}


def _write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def append_load(path, backend, pins, key, module, entry):
    doc = _session(path, backend, pins, key, module)
    doc["loads"].append(entry)
    _write(path, doc)
    return doc


def append_answer(path, backend, pins, key, module, entry):
    doc = _session(path, backend, pins, key, module)
    doc["answers"].append(entry)
    _write(path, doc)
    return doc


def compare(estimate, session, pins, key, tolerance=TOLERANCE_PERCENT):
    """Rows of estimated against measured allocated GB, and an exit code judged on the estimate file's precision."""
    measured = {}
    for load in session.get("loads", []):
        measured[load["precision"]] = load["after"]["allocated_gb"]
    precision = estimate.get("precision")
    if precision not in measured:
        raise KitError(f"the session holds no {precision} load to compare with; it holds: {', '.join(measured) or 'no loads'}")
    rows = []
    order = [precision] + [p for p in measured if p != precision]
    for p in order:
        est = estimate["estimated_gb"] if p == precision else estimate_gb(parts_from_pins(pins, key), p, bits_from_pins(pins))
        diff = (est - measured[p]) / measured[p] * 100 if measured[p] else None
        rows.append({"precision": p, "estimated_gb": round(est, 3), "measured_gb": measured[p],
                     "difference_percent": _round(diff, 1), "source": "estimate file" if p == precision else "kit reference"})
    diff = rows[0]["difference_percent"]
    return rows, 0 if diff is not None and abs(diff) <= tolerance else 1


def get_backend():
    return TorchBackend()


class TorchBackend:
    """The real backend. PyTorch and Transformers are imported inside the methods that need them."""

    def _torch(self):
        try:
            import torch
        except ImportError:
            return None
        return torch

    def available(self):
        torch = self._torch()
        return bool(torch and torch.cuda.is_available())

    def device(self):
        torch = self._torch()
        props = torch.cuda.get_device_properties(0)
        return {"class": "cuda-gpu", "name": props.name, "memory_gb": round(props.total_memory / 1e9, 2)}

    def installed_version(self, name):
        from importlib import metadata
        try:
            return metadata.version(name).split("+")[0]
        except metadata.PackageNotFoundError:
            return None

    def versions(self):
        out = {"python": sys.version.split()[0]}
        for name in ("torch", "transformers", "bitsandbytes", "peft", "accelerate"):
            out[name] = self.installed_version(name)
        return out

    def _card_used_mib(self):
        import subprocess
        try:
            done = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=15)
            return int(done.stdout.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def memory(self):
        torch = self._torch()
        torch.cuda.synchronize()
        return {"allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
                "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3), "card_used_mib": self._card_used_mib()}

    def reset_peak(self):
        self._torch().cuda.reset_peak_memory_stats()

    def peak_allocated_gb(self):
        return self._torch().cuda.max_memory_allocated() / 1e9

    def load(self, repo, revision, precision, quantisation):
        torch = self._torch()
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        kwargs = {"revision": revision, "device_map": {"": 0}}
        if precision == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type=quantisation["type"],
                bnb_4bit_use_double_quant=quantisation["double"],
                bnb_4bit_compute_dtype=getattr(torch, quantisation["compute_dtype"]))
        else:
            kwargs["dtype"] = torch.bfloat16
        try:
            model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
        except torch.cuda.OutOfMemoryError:
            raise KitError("the GPU ran out of memory while loading; free it (restart the session) or use nf4") from None
        except OSError as exc:
            raise KitError(f"the model could not be downloaded or read: {exc}") from None
        model.footprint_gb = model.get_memory_footprint() / 1e9
        model.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        return model

    def generate(self, handle, messages, template_kwargs, decoding):
        torch = self._torch()
        tok = handle.tokenizer
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
        inputs = tok(text, return_tensors="pt").to("cuda")
        # A handle made by load_train carries the training compute type; answers are then given under the same autocast.
        compute = getattr(handle, "compute_dtype", None)
        context = torch.autocast("cuda", dtype=getattr(torch, compute)) if compute else contextlib.nullcontext()
        with torch.no_grad(), context:
            out = handle.generate(**inputs, max_new_tokens=decoding["max_new_tokens"], do_sample=False)
        new = out[0][inputs["input_ids"].shape[1]:]
        return {"text": tok.decode(new, skip_special_tokens=True), "tokens_in": int(inputs["input_ids"].shape[1]),
                "tokens_out": int(new.shape[0]), "prompt_tail": text.splitlines()[-3:]}

    def part_counts(self, handle):
        import torch
        embedding = quantised = other = 0
        seen = set()
        for _, module in handle.named_modules():
            if isinstance(module, torch.nn.Embedding):
                for p in module.parameters():
                    seen.add(id(p))
                    embedding += p.numel()
            elif hasattr(module, "in_features") and hasattr(module, "out_features") and "4bit" in type(module).__name__.lower():
                for p in module.parameters():
                    seen.add(id(p))
                quantised += module.in_features * module.out_features
        for p in handle.parameters():
            if id(p) not in seen:
                other += p.numel()
        return {"embedding": embedding, "quantised_linear": quantised, "other": other}

    # --- module 12: training and adapters -------------------------------------------------------------------

    def load_tokenizer(self, repo, revision):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise KitError("the tokenizer needs the transformers package, which is not installed here. "
                           "Run this in a GPU session (module 11 lab, part B)") from None
        try:
            return AutoTokenizer.from_pretrained(repo, revision=revision)
        except OSError as exc:
            raise KitError(f"the tokenizer could not be downloaded or read: {exc}") from None

    def encode_record(self, tok, messages, template_kwargs):
        """(prompt token ids, answer token ids). The prompt is the chat template up to the assistant's turn."""
        prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **template_kwargs)
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tok(messages[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        return list(prompt_ids), list(answer_ids)

    def decode(self, tok, ids):
        return tok.decode(ids)

    def load_train(self, repo, revision, load, compute_dtype):
        """Load the base model for training or for answering with an adapter. `load` is nf4 or fp16."""
        torch = self._torch()
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        dtype = getattr(torch, compute_dtype)
        kwargs = {"revision": revision, "device_map": {"": 0}}
        if load == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        else:
            kwargs["dtype"] = dtype
        try:
            model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
        except torch.cuda.OutOfMemoryError:
            raise KitError("the GPU ran out of memory while loading; restart the session to free it") from None
        except OSError as exc:
            raise KitError(f"the model could not be downloaded or read: {exc}") from None
        model.footprint_gb = model.get_memory_footprint() / 1e9
        model.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        model.compute_dtype = compute_dtype
        return model

    def attach_adapter(self, handle, adapter, load, checkpointing):
        """A LoRA adapter on the loaded model. Only the adapter's weights are trainable afterwards."""
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if load == "nf4":
            model = prepare_model_for_kbit_training(handle, use_gradient_checkpointing=checkpointing)
        else:
            for p in handle.parameters():
                p.requires_grad = False
            if checkpointing:
                handle.gradient_checkpointing_enable()
                handle.enable_input_require_grads()
            model = handle
        config = LoraConfig(r=adapter["r"], lora_alpha=adapter["alpha"], lora_dropout=adapter["dropout"], bias="none",
                            task_type="CAUSAL_LM", target_modules=list(adapter["target_modules"]))
        peft_model = get_peft_model(model, config)
        for name in ("tokenizer", "compute_dtype", "footprint_gb"):
            setattr(peft_model, name, getattr(handle, name))
        return peft_model

    def parameter_counts(self, handle):
        # A 4-bit layer stores its weights packed, so p.numel() undercounts it. The library's own count does not.
        if hasattr(handle, "get_nb_trainable_parameters"):
            trainable, total = handle.get_nb_trainable_parameters()
            return int(trainable), int(total)
        trainable = sum(p.numel() for p in handle.parameters() if p.requires_grad)
        return trainable, sum(p.numel() for p in handle.parameters())

    def make_trainer(self, handle, learning_rate, seed):
        return _Trainer(self._torch(), handle, learning_rate, seed)

    def save_adapter(self, handle, folder):
        handle.save_pretrained(str(folder))

    def restore_adapter(self, handle, folder):
        """Put a checkpoint's adapter weights into the adapter that is already attached (for --resume)."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        result = set_peft_model_state_dict(handle, load_file(str(Path(folder) / "adapter_model.safetensors"), device="cuda"))
        unexpected = getattr(result, "unexpected_keys", None) or []
        if unexpected:
            raise KitError(f"the adapter in {folder} does not fit this config ({len(unexpected)} weights it holds have no place in "
                           "the model). Use the same adapter rank, alpha and target_modules the run was started with")

    def load_adapter(self, handle, folder):
        from peft import PeftModel
        model = PeftModel.from_pretrained(handle, str(folder))
        model.eval()
        for name in ("tokenizer", "compute_dtype", "footprint_gb"):
            setattr(model, name, getattr(handle, name))
        return model

    def generate_adapter_off(self, handle, messages, template_kwargs, decoding):
        with handle.disable_adapter():
            return self.generate(handle, messages, template_kwargs, decoding)


class _Trainer:
    """One optimiser, one gradient scaler, one training step at a time (batch of one record)."""

    def __init__(self, torch, model, learning_rate, seed):
        self.torch, self.model = torch, model
        self.compute = getattr(torch, model.compute_dtype)
        self.opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda")
        self.oom = tuple(t for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)) if t)
        torch.manual_seed(seed)
        model.train()

    def permutation(self, n):
        return self.torch.randperm(n).tolist()

    def _forward(self, prompt_ids, answer_ids):
        torch = self.torch
        ids = torch.tensor([prompt_ids + answer_ids], device="cuda")
        labels = torch.tensor([[-100] * len(prompt_ids) + answer_ids], device="cuda")
        with torch.autocast("cuda", dtype=self.compute):
            return self.model(input_ids=ids, labels=labels).loss

    def step(self, prompt_ids, answer_ids, scale=1.0, update=True):
        """One record. The gradient is added to what is waiting; with update=True the waiting gradients are applied."""
        try:
            loss = self._forward(prompt_ids, answer_ids)
            self.scaler.scale(loss if scale == 1.0 else loss * scale).backward()
            value = loss.item()
            if update:
                self.update()
            return value
        except self.oom as exc:
            self.opt.zero_grad(set_to_none=True)
            raise OutOfMemory(str(exc).splitlines()[0] if str(exc) else "out of memory") from None

    def update(self):
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)

    def validation_loss(self, items):
        """The mean loss over the encoded records, no gradients. The model goes back to training mode afterwards."""
        torch = self.torch
        self.model.eval()
        try:
            with torch.no_grad():
                losses = [self._forward(item["prompt"], item["answer"]).item() for item in items]
        except self.oom as exc:
            torch.cuda.empty_cache()
            raise OutOfMemory(str(exc).splitlines()[0] if str(exc) else "out of memory") from None
        finally:
            self.model.train()
        return sum(losses) / len(losses)

    def save_state(self, folder, extra):
        """Optimiser, gradient scaler, random generators and the loop's position (`extra`), next to the adapter in `folder`."""
        torch = self.torch
        torch.save({"opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(), "extra": extra}, Path(folder) / "state.pt")

    def load_state(self, folder):
        """The other half of save_state. Returns the loop's position. The file is one this kit wrote, so full unpickling is fine."""
        torch = self.torch
        state = torch.load(Path(folder) / "state.pt", weights_only=False)
        self.opt.load_state_dict(state["opt"])
        self.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        return state["extra"]
