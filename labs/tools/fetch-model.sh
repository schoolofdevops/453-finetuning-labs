#!/usr/bin/env bash
# Fetches one pinned model: the GGUF file and its model card. Safe to run again: it never removes anything.
# Run from labs/:  bash tools/fetch-model.sh <key>     (key: a model in pins.json, e.g. base, base-small, base-alt)
# Exit codes: 0 ready; 2 it could not finish (wrong folder, unknown key, download failed,
# or the model file does not match its pinned checksum).
set -u

if [ ! -f pyproject.toml ] || [ ! -d tools ]; then
  echo "error: run this from the labs/ folder: cd labs && bash tools/fetch-model.sh KEY" >&2
  exit 2
fi
if [ $# -ne 1 ]; then
  echo "usage: bash tools/fetch-model.sh KEY   (a model key from pins.json, for example: base)" >&2
  exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed. Follow the Environment page, then run this again." >&2
  exit 2
fi
key="$1"

# The pin for this key, read from pins.json (the one place that holds it).
pin="$(uv run --quiet --no-project --python 3.12 python -c '
import json, sys
models = json.load(open("pins.json"))["models"]
key = sys.argv[1]
if key not in models:
    sys.exit("unknown model key %r; pins.json has: %s" % (key, ", ".join(models)))
m, g = models[key], models[key]["gguf"]
print(m["repo"], m["revision"], g["repo"], g["revision"], g["file"], g["precision"], g["sha256"], g["bytes"], sep="\n")
' "$key")" || {
  echo "error: could not read the pin for $key from pins.json" >&2
  exit 2
}
{
  read -r repo
  read -r revision
  read -r gguf_repo
  read -r gguf_revision
  read -r file
  read -r precision
  read -r sha256
  read -r bytes
} <<< "$pin"

sha_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1; else sha256sum "$1" | cut -d' ' -f1; fi
}
gb() {
  awk -v b="$1" 'BEGIN { printf "%.2f", b / 1e9 }'
}

model=".cache/models/${key}-${precision}.gguf"
mkdir -p .cache/models .cache/cards || exit 2
if [ ! -f "$model" ]; then
  echo "downloading $file (about $(gb "$bytes") GB) ..." >&2
  url="https://huggingface.co/${gguf_repo}/resolve/${gguf_revision}/${file}"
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

card=".cache/cards/${key}.md"
if [ ! -f "$card" ]; then
  url="https://huggingface.co/${repo}/resolve/${revision}/README.md"
  if ! curl -L --fail --silent --show-error -o "${card}.part" "$url"; then
    echo "error: the model card download failed. Check your network and run this again." >&2
    exit 2
  fi
  mv "${card}.part" "$card" || exit 2
fi

echo "model $key verified: $model ($(gb "$(wc -c < "$model" | tr -d ' ')") GB)"
echo "card saved: $card"
