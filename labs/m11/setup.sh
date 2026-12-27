#!/usr/bin/env bash
# Brings the module 11 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m11/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a file is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m11 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m11/setup.sh" >&2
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

for f in m11/starter/memory.py m11/starter/test_memory.py m11/supplied/gpu-session.json gpu/requirements.lock gpu/notebooks/m11.ipynb; do
  [ -f "$f" ] || { echo "error: $f is missing. Get the latest copy of the labs repository." >&2; exit 2; }
done

mkdir -p m11/work/report || exit 2
# The three test cases belong to the lab, not to you: they are copied once and never replaced.
[ -f m11/work/test_memory.py ] || cp m11/starter/test_memory.py m11/work/test_memory.py || exit 2
echo "m11/work is ready: test_memory.py is there, memory.py is not yet (you copy it from m11/starter)"
