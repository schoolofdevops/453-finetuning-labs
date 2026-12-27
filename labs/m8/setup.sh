#!/usr/bin/env bash
# Brings the module 8 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m8/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a recorded incident or the practice set is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m8 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m8/setup.sh" >&2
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

if [ ! -f m8/supplied/records-flawed.jsonl ]; then
  echo "error: the practice set m8/supplied/records-flawed.jsonl is missing. Get the latest copy of the labs repository." >&2
  exit 2
fi
echo "practice set: $(wc -l < m8/supplied/records-flawed.jsonl | tr -d ' ') records in m8/supplied/records-flawed.jsonl (made from the twelve incidents, not the real training set)"

mkdir -p m8/work/report || exit 2
echo "m8/work is ready"
