#!/usr/bin/env bash
# Brings the module 7 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m7/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a recorded incident or the fixture is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m7 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m7/setup.sh" >&2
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

count="$(ls -d shared/bundles/seed/inc-* 2>/dev/null | wc -l | tr -d ' ')"
if [ "$count" -lt 12 ]; then
  echo "error: only $count recorded incidents found in shared/bundles/seed, expected 12. Get the latest copy of the labs repository." >&2
  exit 2
fi
echo "$count incidents found in shared/bundles/seed"

if [ ! -f m7/supplied/bundles/inc-9001/bundle.json ]; then
  echo "error: the fixture m7/supplied/bundles/inc-9001 is missing. Get the latest copy of the labs repository." >&2
  exit 2
fi
echo "fixture inc-9001 (fake secrets, not a recorded incident) is in m7/supplied/bundles"

mkdir -p m7/work || exit 2
echo "m7/work is ready"
