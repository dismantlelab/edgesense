# Retrain and evaluate EdgeText v3

Run commands from the repository root. Use Bash, GNU coreutils, SQLite with FTS5 and a CUDA-capable machine for the full benchmark. The recorded experiment used Python 3.13, a Tesla T4 and the [recorded dependencies](requirements.txt). Install the appropriate PyTorch build first.

```sh
python -m pip install -r experiments/v3/requirements.txt
python -m pip install --no-deps -e .
bash scripts/reproduce.sh
```

Each run uses a new folder under `runs/`. The script prints its absolute path. The released checkpoints and benchmark records stay unchanged. The replay downloads two feature encoders, the Google text comparison weights and the public input files. Allow extra disk space for cached vectors and datasets. Asset checksums are verified before training.

## Resume after interruption

Use the folder printed by the first run, replacing the example suffix below.

```sh
bash scripts/reproduce.sh --resume runs/v3.ABC12345
```

Keep the entire run folder. The launcher verifies the code and input manifest, skips completed downloads and reuses complete feature arrays. An interrupted download restarts. The small task heads train again from the existing arrays. A changed source manifest requires a new run to avoid mixing incompatible vectors.

To check preparation without a GPU or downloads, use `bash scripts/reproduce.sh --prepare-only`. To continue that run later, pass the printed directory to `--resume`.

## Pipeline

| Stage | Source |
| --- | --- |
| Prepare models and data | [download.py](../../src/edgesense/download.py), [corpora.py](corpora.py) |
| Encode training, validation and test data | [features.py](features.py), [extra.py](extra.py), [google_text.py](google_text.py) |
| Fit independent and ensemble heads | [train_independent.py](train_independent.py), [train.py](train.py) |
| Validate inference against cached vectors | [smoke.py](smoke.py) |
| Compute scores and paired intervals | [evaluate.py](evaluate.py) |
| Evaluate keyword scoring and corpus centering | [keywords.py](keywords.py), [centering.py](centering.py) |
| Time query encoding | [latency.py](latency.py) |
| Compare tensors and metrics with the original release | [compare_runs.py](compare_runs.py) |

The v3 pipeline starts with the trained v2 backbone. For the earlier training stages, see [v1](../v1/README.md) and [v2](../v2/README.md). The Google reference only participates in evaluation. Run the latency test on an otherwise idle GPU. Numerical differences are possible across software and hardware configurations.

## Use a retrained model

Pass the run folder to the API so that the encoder reads the new heads, tokenizer and downloaded models from the same run.

```python
from edgesense import EdgeText

model = EdgeText(folder="runs/v3.ABC12345")
print(model.encode(["An example sentence."]).shape)
```
