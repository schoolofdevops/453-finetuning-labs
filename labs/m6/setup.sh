#!/usr/bin/env bash
# Brings the module 6 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m6/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, or a recorded incident is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m6 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m6/setup.sh" >&2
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

mkdir -p m6/work/predictions m6/work/runs || exit 2
for f in m6/supplied/predictions/*.jsonl; do
  [ -f "m6/work/predictions/$(basename "$f")" ] || cp "$f" m6/work/predictions/
done
for f in m6/supplied/runs/*.json; do
  [ -f "m6/work/runs/$(basename "$f")" ] || cp "$f" m6/work/runs/
done
echo "$(ls m6/work/predictions | wc -l | tr -d ' ') prediction files are ready in m6/work/predictions"
