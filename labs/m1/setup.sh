#!/usr/bin/env bash
# Brings the module 1 lab to its start state. Safe to run again: it never removes your work.
# Run from labs/:  bash m1/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (uv is missing, or the wrong folder).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m1 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m1/setup.sh" >&2
  exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed. Follow the Environment page, then run this again." >&2
  exit 2
fi

version="$(uv run --quiet python --version 2>&1)" || {
  echo "error: uv could not start Python: $version" >&2
  exit 2
}
mkdir -p m1/work || exit 2

echo "$version"
echo "m1/work is ready"
