#!/usr/bin/env bash
# Copies the school's prediction files (and their run manifests) for the systems you name into m10/work.
# Run from labs/:  bash m10/supplied/use.sh B1 B2 B3
set -u
[ -d m10/supplied/predictions ] || { echo "error: run this from the labs/ folder" >&2; exit 2; }
[ $# -gt 0 ] || { echo "usage: bash m10/supplied/use.sh B1 B2 ..." >&2; exit 2; }
mkdir -p m10/work/predictions m10/work/runs
for s in "$@"; do
  file="$(ls m10/supplied/predictions/$s-val-*.jsonl 2>/dev/null | head -n 1)"
  [ -n "$file" ] || { echo "error: no supplied file for $s" >&2; exit 2; }
  id="$(basename "$file" .jsonl)"; id="${id#$s-val-}"
  cp "$file" m10/work/predictions/ && cp "m10/supplied/runs/$id.json" m10/work/runs/ || exit 2
  echo "$s: copied (evidence: supplied)"
done
