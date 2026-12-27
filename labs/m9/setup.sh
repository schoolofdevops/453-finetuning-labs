#!/usr/bin/env bash
# Brings the module 9 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m9/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a recorded incident or the model file is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m9 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m9/setup.sh" >&2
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

seed="$(ls -d shared/bundles/seed/inc-* 2>/dev/null | wc -l | tr -d ' ')"
if [ "$seed" -lt 12 ]; then
  echo "error: only $seed recorded incidents found in shared/bundles/seed, expected 12. Get the latest copy of the labs repository." >&2
  exit 2
fi
val="$(ls -d shared/bundles/val/inc-* 2>/dev/null | wc -l | tr -d ' ')"
if [ "$val" -lt 30 ]; then
  echo "error: only $val validation incidents found in shared/bundles/val, expected 30. Get the latest copy of the labs repository." >&2
  exit 2
fi
echo "$seed training-side incidents in shared/bundles/seed, $val validation incidents in shared/bundles/val"

if [ ! -f .cache/models/base-q4_k_m.gguf ]; then
  echo "error: the model file is missing. Run bash m2/setup.sh first; it downloads the model once." >&2
  exit 2
fi
echo "model file: present"

mkdir -p m9/work || exit 2
echo "m9/work is ready"
