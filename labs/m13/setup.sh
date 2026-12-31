#!/usr/bin/env bash
# Brings the module 13 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m13/setup.sh      (on your laptop, and in the notebook session)
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, no way to run Python, a file is missing or does not match its checksum).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m13 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m13/setup.sh" >&2
  exit 2
fi

# In a notebook session the packages are already installed and the ft command is on the PATH: nothing to sync there.
# On a laptop, uv builds the locked environment.
if command -v ft >/dev/null 2>&1; then
  PY=(python3)
  echo "ft is already installed here; skipping uv sync"
elif command -v uv >/dev/null 2>&1; then
  uv sync --quiet || { echo "error: uv sync failed" >&2; exit 2; }
  PY=(uv run --quiet python)
else
  echo "error: uv is not installed. Follow the Environment page, then run this again." >&2
  exit 2
fi
version="$("${PY[@]}" --version 2>&1)" || {
  echo "error: could not start Python: $version" >&2
  exit 2
}
echo "$version"

for f in shared/datasets/v1/train.jsonl.gz shared/datasets/v1/val.jsonl shared/datasets/v1/manifest.json \
         m13/starter/train.json m13/starter/pick.json m13/supplied/use.sh gpu/requirements.lock gpu/notebooks/m13.ipynb; do
  [ -f "$f" ] || { echo "error: $f is missing. Get the latest copy of the labs repository." >&2; exit 2; }
done

mkdir -p m13/work/data || exit 2
# The two data files are unpacked once and checked against the checksums in the manifest. A file that is already there is
# checked, never replaced.
"${PY[@]}" - <<'PYEOF' || exit 2
import gzip, hashlib, json, shutil, sys
from pathlib import Path

base = Path("shared/datasets/v1")
manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
entries = {f["name"]: f for f in manifest["files"]}
for name, source in (("train.jsonl", base / "train.jsonl.gz"), ("val.jsonl", base / "val.jsonl")):
    entry, target = entries[name], Path("m13/work/data") / name
    created = not target.exists()
    if created:
        if source.suffix == ".gz":
            with gzip.open(source, "rb") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            shutil.copyfile(source, target)
    data = target.read_bytes()
    sha, lines = hashlib.sha256(data).hexdigest(), data.count(b"\n")
    if sha != entry["sha256"] or lines != entry["records"]:
        print(f"error: {target} does not match the school's copy (expected {entry['records']} records, sha256 {entry['sha256'][:12]}...; "
              f"found {lines} records, sha256 {sha[:12]}...). Delete it and run this again.", file=sys.stderr)
        sys.exit(2)
    print(f"{target}: {lines} records, sha256 {sha[:12]}... " + ("(unpacked)" if created else "(already there, checked)"))
PYEOF

# The two files you work on are copied once and never replaced.
for f in train.json pick.json; do
  [ -f "m13/work/$f" ] || cp "m13/starter/$f" "m13/work/$f" || exit 2
done
echo "m13/work is ready: data/train.jsonl, data/val.jsonl, train.json and pick.json are there"
