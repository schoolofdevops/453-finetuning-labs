#!/usr/bin/env bash
# Brings the module 3 lab to its start state. Safe to run again: it never removes your work.
# Run from labs/:  bash m3/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (a tool is missing, wrong folder, a download failed,
# or a model file does not match its pinned checksum).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m3 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m3/setup.sh" >&2
  exit 2
fi
for tool in uv llama-server; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: $tool is not installed. Follow the Environment page, then run this again." >&2
    exit 2
  fi
done

uv sync --quiet || { echo "error: uv sync failed" >&2; exit 2; }
version="$(uv run --quiet python --version 2>&1)" || {
  echo "error: uv could not start Python: $version" >&2
  exit 2
}
echo "$version"

echo "the first run downloads about 2.9 GB for the two new model files and can take a while ..." >&2
for key in base base-small base-alt; do
  bash tools/fetch-model.sh "$key" || exit 2
done

mkdir -p m3/work || exit 2
echo "m3/work is ready"
