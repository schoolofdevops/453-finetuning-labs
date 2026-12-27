"""Starts, stops and inspects the local model server (`llama-server`)."""
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import KitError


def model_file(pins, key, cache):
    """Path of the model file in the cache: <key>-<precision>.gguf."""
    try:
        gguf = pins["models"][key]["gguf"]
    except KeyError:
        raise KitError(f"unknown model key {key!r}; pins.json has: {', '.join(pins['models'])}") from None
    return Path(cache) / "models" / f"{key}-{gguf['precision']}.gguf"


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_settings(cache):
    try:
        return json.loads((Path(cache) / "server.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _port_in_use(host, port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def _healthy(url):
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
            return json.load(response).get("status") == "ok"
    except (urllib.error.URLError, OSError, ValueError):
        return False


def start(pins, key, cache, ctx=None, binary="llama-server", timeout=120.0):
    """Start the server detached and wait until it is healthy. Returns its URL."""
    cache = Path(cache)
    host, port = pins["server"]["host"], pins["server"]["port"]
    url = f"http://{host}:{port}"
    running = _read_settings(cache)
    if running and _alive(running["pid"]):
        raise KitError(f"a server is already running at {running['url']} (pid {running['pid']}). Stop it with: uv run ft serve --stop")
    model = model_file(pins, key, cache)
    if not model.is_file():
        raise KitError(f"model file not found: {model}. Run the module's setup script from labs/ (for example: bash m2/setup.sh) to download it.")
    if shutil.which(binary) is None:
        raise KitError(f"{binary} was not found on PATH. Install llama.cpp as the Environment page describes.")
    if _port_in_use(host, port):
        raise KitError(f"port {port} is already in use by another program. Stop that program, then run this again.")
    ctx = ctx or pins["limits"]["context_tokens"]
    cache.mkdir(parents=True, exist_ok=True)
    log_path = cache / "server.log"
    command = [binary, "-m", str(model), "--host", host, "--port", str(port), "-c", str(ctx),
               "--reasoning", "off", "--no-webui", "-a", key]
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    settings = {"pid": process.pid, "url": url, "ctx": ctx, "model": str(model), "key": key}
    (cache / "server.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            _forget(cache)
            raise KitError(f"the server exited with code {process.returncode} before it was ready. See {log_path}")
        if _healthy(url):
            return url
        time.sleep(0.5)
    _terminate(process.pid)
    process.wait()
    _forget(cache)
    raise KitError(f"the server did not become healthy within {int(timeout)} seconds. See {log_path}")


def _forget(cache):
    path = Path(cache) / "server.json"
    if path.exists():
        path.unlink()


def _terminate(pid):
    """SIGTERM, then SIGKILL after ten seconds."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(100):
        try:
            os.waitpid(pid, os.WNOHANG)  # reap the process when it is our own child
        except ChildProcessError:
            pass
        if not _alive(pid) or _is_zombie(pid):
            return
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)


def _is_zombie(pid):
    done = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return done.stdout.strip().startswith("Z") or not done.stdout.strip()


def stop(cache):
    """Stop the recorded server. Returns True when one was stopped, False when none was running."""
    settings = _read_settings(cache)
    if settings is None:
        return False
    was_running = _alive(settings["pid"])
    if was_running:
        _terminate(settings["pid"])
    _forget(cache)
    return was_running


def _rss_gb(pid):
    done = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    try:
        return int(done.stdout.strip()) * 1024 / 1e9
    except ValueError:
        return 0.0


def status(cache):
    """A dict: running (bool) and, when running, pid, url, key, ctx, model_gb and rss_gb."""
    settings = _read_settings(cache)
    if settings is None or not _alive(settings["pid"]) or _is_zombie(settings["pid"]):
        return {"running": False}
    model = Path(settings["model"])
    return {"running": True, "pid": settings["pid"], "url": settings["url"], "key": settings.get("key"), "ctx": settings["ctx"],
            "model_gb": model.stat().st_size / 1e9 if model.exists() else 0.0, "rss_gb": _rss_gb(settings["pid"])}
