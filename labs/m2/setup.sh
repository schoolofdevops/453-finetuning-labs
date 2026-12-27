#!/usr/bin/env bash
# Brings the module 2 lab to its start state. Safe to run again: it never removes your work.
# Run from labs/:  bash m2/setup.sh
# Exit codes: 0 ready; 2 the lab cannot start (a tool is missing, wrong folder, download failed,
# or the model file does not match its pinned checksum).
set -u

if [ ! -f pyproject.toml ] || [ ! -d m2 ]; then
  echo "error: run this from the labs/ folder: cd labs && bash m2/setup.sh" >&2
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

# The pinned model source, read from pins.json (the one place that holds it).
{
  read -r repo
  read -r revision
  read -r file
  read -r precision
  read -r sha256
} < <(uv run --quiet python -c '
import json
g = json.load(open("pins.json"))["models"]["base"]["gguf"]
print(g["repo"], g["revision"], g["file"], g["precision"], g["sha256"], sep="\n")
')
if [ -z "${sha256:-}" ]; then
  echo "error: could not read the model pin from pins.json" >&2
  exit 2
fi

sha_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1; else sha256sum "$1" | cut -d' ' -f1; fi
}

model=".cache/models/base-${precision}.gguf"
mkdir -p .cache/models || exit 2
if [ ! -f "$model" ]; then
  echo "downloading the model file (about 1.1 GB) ..." >&2
  url="https://huggingface.co/${repo}/resolve/${revision}/${file}"
  if ! curl -L --fail --silent --show-error -o "${model}.part" "$url"; then
    echo "error: the download failed. Check your network and run this again." >&2
    exit 2
  fi
  if [ "$(sha_of "${model}.part")" != "$sha256" ]; then
    echo "error: the downloaded file does not match the pinned checksum. Move ${model}.part away and run this again." >&2
    exit 2
  fi
  mv "${model}.part" "$model" || exit 2
elif [ "$(sha_of "$model")" != "$sha256" ]; then
  echo "error: $model does not match the pinned checksum. Move it away and run this again to download it afresh." >&2
  exit 2
fi

mkdir -p m2/work || exit 2
size="$(wc -c < "$model" | tr -d ' ')"

echo "$version"
echo "model file verified: $model ($(awk -v b="$size" 'BEGIN { printf "%.2f", b / 1e9 }') GB)"
echo "m2/work is ready"
