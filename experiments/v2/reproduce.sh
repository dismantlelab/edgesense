#!/usr/bin/env bash
# Start from the unpacked project. Inputs and logs are created in a separate run.
set -euo pipefail
cd "$(dirname "$0")"
run=$(mktemp -d "$PWD/repro.XXXXXX")
echo "Experiment directory $run"
mkdir -p "$run/edge_text_v1/edge" "$run/edge_text_v2"
cp baseline/{prepare.py,fetch.py,DATA_SHA256SUMS,tokenizer.json} "$run/edge_text_v1/"
cp ../v1/runtime/edge.onnx baseline/{embed.py,tokenizer.json} "$run/edge_text_v1/edge/"
python ../../scripts/restore.py --v1-only
cp src/*.py src/*.cpp measurements/{audit.json,sources.sha256} baseline/tokenizer.json ../v1/weights/qa.safetensors "$run/edge_text_v2/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
cd "$run/edge_text_v1"
python fetch.py
sha256sum -c DATA_SHA256SUMS
python prepare.py
cd "$run/edge_text_v2"
ln -s ../edge_text_v1/data data
mkdir -p nf ref
for f in corpus.jsonl queries.jsonl qrels/test.tsv; do
  curl -fsSL --retry 2 -o "nf/${f##*/}" "https://huggingface.co/datasets/mteb/nfcorpus/resolve/main/$f"
done
python prepare2.py
sha256sum -c sources.sha256
python -u fit.py >fit.log
python choose.py
python convert.py selected.safetensors
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=fast release/edge_kernel.cpp -o release/libedge.so
python release/runtime.py
if [[ "${1:-}" == "--train-only" ]];then exit 0;fi
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fsSL --retry 2 -o "ref/$f" "https://huggingface.co/google/embeddinggemma-2/resolve/main/$f"
done
echo "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79  ref/model.safetensors" | sha256sum -c -
export TOKENIZERS_PARALLELISM=false
python -u ref2.py
python -c "from google_text import encode; from bench import evaluate; evaluate(encode,[768,192,128],'reference64')"
python -u test2.py
python -u timing.py
python -u interleave.py
python -u index_test.py
python -u fast_test.py
