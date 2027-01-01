#!/usr/bin/env bash
# Copies the school's own run (train log, run manifest, prediction files, scores) into m14/work, for a learner with no GPU.
# It never replaces a file you already have. The trained adapter is 70 MB and is not supplied here.
# Run from labs/:  bash m14/supplied/use.sh
# Exit codes: 0 copied; 2 the supplied results are missing or this is the wrong folder.
set -u
[ -d m14/supplied ] || { echo "error: run this from the labs/ folder: cd labs && bash m14/supplied/use.sh" >&2; exit 2; }
if [ ! -d m14/supplied/results ] || [ -z "$(ls -A m14/supplied/results 2>/dev/null)" ]; then
  echo "error: m14/supplied/results is missing or empty. Get the latest copy of the labs repository." >&2
  exit 2
fi
copied=0; kept=0
while IFS= read -r file; do
  rel="${file#m14/supplied/results/}"
  target="m14/work/$rel"
  if [ -e "$target" ]; then
    kept=$((kept + 1))
  else
    mkdir -p "$(dirname "$target")" && cp "$file" "$target" || exit 2
    copied=$((copied + 1))
  fi
done < <(find m14/supplied/results -type f | sort)
echo "supplied results: $copied files copied into m14/work, $kept already there and left alone (evidence: supplied)"
echo "The adapter itself is not supplied (70 MB)."
