#!/usr/bin/env bash
# Brings the module 14 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m14/setup.sh      (on your laptop, and in the notebook session)
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, no way to run Python, a file is missing or does not match its checksum).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m14 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m14/setup.sh" >&2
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
         shared/datasets/v2/added-config-wrong-command.jsonl.gz shared/datasets/v2/manifest.json \
         m14/starter/train-v1.json m14/starter/train-v2.json m14/starter/changes.json m14/starter/candidate.json \
         m14/supplied/v1/runs/20261230T045317-0e43.json m14/supplied/v1/runs/20261230T060157-bf73.json \
         m14/supplied/v1/train-logs/20261230T045317-0e43.jsonl m14/supplied/v1/predictions/F1-val-20261230T060157-bf73.jsonl \
         m14/supplied/use.sh gpu/requirements.lock gpu/notebooks/m14.ipynb; do
  [ -f "$f" ] || { echo "error: $f is missing. Get the latest copy of the labs repository." >&2; exit 2; }
done

mkdir -p m14/work/data || exit 2
# The three data files are unpacked once and checked against the checksums in the manifests. A file that is already there is
# checked, never replaced. train-v2.jsonl is not made here: you make it in the lab.
"${PY[@]}" - <<'PYEOF' || exit 2
import gzip, hashlib, json, shutil, sys
from pathlib import Path

jobs = (
    ("shared/datasets/v1", "train.jsonl", "train.jsonl.gz"),
    ("shared/datasets/v1", "val.jsonl", "val.jsonl"),
    ("shared/datasets/v2", "added-config-wrong-command.jsonl", "added-config-wrong-command.jsonl.gz"),
)
for folder, name, packed in jobs:
    base = Path(folder)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    entry = {f["name"]: f for f in manifest["files"]}[name]
    source, target = base / packed, Path("m14/work/data") / name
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

# The evidence of adapter v1 (its training run and its answers) is copied once and never replaced.
while IFS= read -r file; do
  rel="${file#m14/supplied/v1/}"
  target="m14/work/$rel"
  if [ ! -e "$target" ]; then
    mkdir -p "$(dirname "$target")" && cp "$file" "$target" || exit 2
  fi
done < <(find m14/supplied/v1 -type f | sort)

# The files you work on are copied once and never replaced.
for f in train-v1.json train-v2.json changes.json candidate.json; do
  [ -f "m14/work/$f" ] || cp "m14/starter/$f" "m14/work/$f" || exit 2
done
echo "m14/work is ready: data/ (train, val and the 60 added records), the evidence of adapter v1, train-v1.json, train-v2.json, changes.json and candidate.json"
