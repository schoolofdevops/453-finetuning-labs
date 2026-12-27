#!/usr/bin/env bash
# Brings the module 5 lab to its start state. Safe to run again: it never removes your work.
# Run from labs/:  bash m5/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a recorded incident is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m5 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m5/setup.sh" >&2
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

for n in 0001 0002 0003 0004; do
  if [ ! -d "shared/bundles/seed/inc-$n" ]; then
    echo "error: the recorded incident inc-$n is missing from shared/bundles/seed. Get the latest copy of the labs repository." >&2
    exit 2
  fi
done
echo "4 incidents found in shared/bundles/seed"

mkdir -p m5/work || exit 2
echo "m5/work is ready"
