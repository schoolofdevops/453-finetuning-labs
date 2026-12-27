#!/usr/bin/env bash
# Brings the module 12 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m12/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a file is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m12 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m12/setup.sh" >&2
  exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed. Follow the Environment page, then run this again." >&2
  exit 2
fi

uv sync --quiet || { echo "error: uv sync failed" >&2; exit 2; }
version="$(uv run --quiet python --version 2>&1)" || {
  echo "error: uv could not start Python: $version" >&2
  exit 2
}
echo "$version"

for f in m12/starter/train.json m12/starter/lora.py m12/starter/test_lora.py m12/supplied/train-16.jsonl m12/supplied/use.sh gpu/requirements.lock gpu/notebooks/m12.ipynb; do
  [ -f "$f" ] || { echo "error: $f is missing. Get the latest copy of the labs repository." >&2; exit 2; }
done

mkdir -p m12/work || exit 2
# The three test cases belong to the lab, not to you: they are copied once and never replaced.
[ -f m12/work/test_lora.py ] || cp m12/starter/test_lora.py m12/work/test_lora.py || exit 2
echo "m12/work is ready: test_lora.py is there, lora.py is not yet (you copy it from m12/starter)"
