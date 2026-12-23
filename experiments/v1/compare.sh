#!/usr/bin/env bash
set -euo pipefail
mkdir -p ref
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fLsS --retry 2 -o "ref/$f" "https://huggingface.co/google/embeddinggemma-2/resolve/main/$f"
done
echo "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79  ref/model.safetensors" | sha256sum -c -
python reference.py
