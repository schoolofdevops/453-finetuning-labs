#!/usr/bin/env bash
# Copies the school's own run (manifests, log, predictions, scores, reports) into m12/work, for a learner with no GPU.
# It never replaces a file you already have. The trained adapter is 67 MB and is not supplied.
# Run from labs/:  bash m12/supplied/use.sh
# Exit codes: 0 copied; 2 the supplied results are missing or this is the wrong folder.
set -u
[ -d m12/supplied ] || { echo "error: run this from the labs/ folder: cd labs && bash m12/supplied/use.sh" >&2; exit 2; }
if [ ! -d m12/supplied/results ] || [ -z "$(ls -A m12/supplied/results 2>/dev/null)" ]; then
  echo "error: m12/supplied/results is missing or empty. Get the latest copy of the labs repository." >&2
  exit 2
fi
copied=0; kept=0
while IFS= read -r file; do
  rel="${file#m12/supplied/results/}"
  target="m12/work/$rel"
  if [ -e "$target" ]; then
    kept=$((kept + 1))
  else
    mkdir -p "$(dirname "$target")" && cp "$file" "$target" || exit 2
    copied=$((copied + 1))
  fi
done < <(find m12/supplied/results -type f | sort)
echo "supplied results: $copied files copied into m12/work, $kept already there and left alone (evidence: supplied)"
echo "The adapter itself is not supplied (67 MB)."
