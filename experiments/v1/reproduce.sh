#!/usr/bin/env bash
set -euo pipefail
# Run from a fresh copy of the training folder, with a CUDA GPU.
python fetch.py
sha256sum -c DATA_SHA256SUMS
python prepare.py
python audit.py
python train.py pilot
python train.py 0 4500 base all-nli,quora-duplicates,stackexchange-duplicates,simple-wiki
python train.py 0 2250 news all-nli,quora-duplicates,stackexchange-duplicates,simple-wiki,agnews,agnews base.safetensors
python train.py 0 2500 passage all-nli,quora-duplicates,stackexchange-duplicates,simple-wiki,agnews,natural-questions,natural-questions news.safetensors
python train.py 0 3000 qa all-nli,quora-duplicates,stackexchange-duplicates,simple-wiki,agnews,natural-questions,gooaq,gooaq passage.safetensors
python select_model.py pilot0 pilot2 base news passage qa
python bench.py
python evaluate_edge.py qa
python compact.py
