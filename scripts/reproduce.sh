#!/usr/bin/env bash
# Isolate generated data and models from the checked-in checkpoints.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
prepare_only=false
if [[ ${1:-} == --prepare-only ]]; then prepare_only=true; shift; fi
sources=(scripts/reproduce.sh experiments/v3/{*.py,audit.json,requirements.txt} src/edgesense/{*.py,assets.sha256} src/edgesense/weights/{*.py,*.part??,tokenizer.json})
if [[ $# == 0 ]]; then
    mkdir -p runs
    run=$(mktemp -d "$root/runs/v3.XXXXXXXX")
    cp experiments/v3/audit.json src/edgesense/weights/tokenizer.json "$run/"
    cat src/edgesense/weights/selected.safetensors.part?? > "$run/selected.safetensors"
    sha256sum "${sources[@]}" > "$run/.source-hashes"
    (cd "$run" && sha256sum tokenizer.json audit.json > .inputs)
elif [[ $# == 2 && $1 == --resume ]]; then
    run=$(realpath "$2")
    [[ -f "$run/.source-hashes" && -f "$run/.inputs" && "$run" != "$root" ]] ||
        { echo "Expected the original run directory." >&2; exit 1; }
    sha256sum "${sources[@]}" | cmp - "$run/.source-hashes"
    (cd "$run" && sha256sum -c .inputs)
else
    echo 'Usage: bash scripts/reproduce.sh [--prepare-only] [--resume runs/v3.XXXXXXXX]' >&2
    exit 2
fi
echo "Run folder $run"
cd "$run"
echo 'a79e4147139e656501b3fd5e5bfd7e6f28f3eb91bcaa7a6b62713441b25a3b90  selected.safetensors' | sha256sum -c -
mkdir -p cache
if $prepare_only; then exit 0; fi
python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else "A CUDA device is required for the benchmark replay.")'
python -m edgesense.download --evaluation --root "$run"
v3="$root/experiments/v3"
for k in mx e5 edge google; do python "$v3/features.py" "$k"; done
python "$v3/extra.py" edge mx e5 google
python "$v3/train_independent.py" | tee solo.log
python "$v3/train.py" | tee train3.log
python "$v3/smoke.py" | tee smoke_release.log
python "$v3/evaluate.py"
python "$v3/keywords.py"
python "$v3/centering.py"
python "$v3/latency.py"
python "$v3/compare_runs.py" "$root"
