#!/usr/bin/env bash
# Brings the module 10 lab to its start state. Safe to run again: it never replaces a file you already have.
# Run from labs/:  bash m10/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (wrong folder, uv missing, SQLite without FTS5, or a file is missing).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m10 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m10/setup.sh" >&2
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

# The search index needs SQLite's FTS5 module. The Python that uv installs has it.
fts="$(uv run --quiet python -c "import sqlite3; c = sqlite3.connect(':memory:'); c.execute('create virtual table t using fts5(a)'); print('SQLite', sqlite3.sqlite_version, 'with FTS5')" 2>&1)" || {
  echo "error: this Python's SQLite has no FTS5 module. Run the lab with the Python that uv installs (uv run ...), not the system Python." >&2
  exit 2
}
echo "$fts"

val="$(ls -d shared/bundles/val/inc-* 2>/dev/null | wc -l | tr -d ' ')"
if [ "$val" -lt 30 ]; then
  echo "error: only $val validation incidents found in shared/bundles/val, expected 30. Get the latest copy of the labs repository." >&2
  exit 2
fi
docs="$(ls shared/docs/k8s-*.md shared/docs/runbook-*.md 2>/dev/null | wc -l | tr -d ' ')"
if [ "$docs" -lt 12 ] || [ ! -f shared/docs/sources.json ]; then
  echo "error: the retrieval corpus in shared/docs is incomplete ($docs of 12 documents). Get the latest copy of the labs repository." >&2
  exit 2
fi
echo "$val validation incidents, $docs documents in the corpus"

if [ ! -f .cache/models/base-q4_k_m.gguf ]; then
  echo "error: the model file is missing. Run bash m2/setup.sh first; it downloads the model once." >&2
  exit 2
fi
echo "model file: present"

mkdir -p m10/work || exit 2
echo "m10/work is ready"
