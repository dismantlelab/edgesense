# EdgeSense

EdgeSense is an English text embedding project for sentence similarity and document search. It includes **EdgeText v3**, the original independently trained encoder, and earlier ONNX and native CPU implementations.

[Benchmark report](docs/EdgeText-v3-Benchmarks.pdf) · [Training and recovery](experiments/v3/README.md) · [Model card](docs/model-card.md) · [Edge deployment](experiments/v2/INFERENCE.md)

## Run the offline example

Use Python 3.11 or newer. From a checkout on Linux or macOS, create a virtual environment and install the package.

```sh
git clone https://github.com/dismantlelab/edgesense.git
cd edgesense
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m edgesense --independent
```

This uses the bundled 128-dimensional model. It should rank the sentence about an elliptical orbit first. Once dependencies are installed, this mode needs no model downloads or GPU.

## Run the full model

```sh
python -m pip install '.[full]'
python -m edgesense.download
python -m edgesense
```

The download retrieves approximately 2 GB of frozen Mixedbread and E5 weights. Set `EDGESENSE_HOME` before downloading and running to override the default `~/.cache/edgesense`. Inference runs locally. The Google reference and training datasets are only used in experiments.

```python
from edgesense import EdgeText

model = EdgeText()
documents = ["Planets follow elliptical orbits.", "Plants convert light into energy."]
vectors = model.documents(documents)
query = model.query("What shape is Earth's orbit?")[0]
print(documents[int((vectors @ query).argmax())])

a, b = model.encode(["A puppy runs.", "A dog is running."])
print(float(a @ b))
```

Use `query()` and `documents()` together for retrieval. Use `encode()` on both sides for sentence similarity. Keep a separate index for each model and task. The returned vectors have unit length. The input limit is 512 tokens per encoder, including any instructions and special tokens.

## Choose a model

| Need | API | Output |
| --- | --- | --- |
| Offline inference without external encoders | `EdgeText(independent=True)` | 128 dimensions |
| Trained v3 ensemble | `EdgeText()` | 2,176 dimensions |
| Dense search with the two pretrained encoders | `EdgeText(equal=True)` | 2,048 dimensions |
| Search a small collection with keyword matching | `HybridSearch(documents)` | Ranked matches |
| ONNX or native C++ deployment | [v2 runtime](experiments/v2/runtime) | 128 dimensions |

The equal blend scored higher than the learned v3 retrieval head on both tested search collections. For an in-memory index, try the additional 5% BM25 keyword weight selected on Natural Questions. This needs SQLite FTS5 and the full model downloads.

```python
from edgesense import HybridSearch

index = HybridSearch(["Planets follow elliptical orbits.", "Plants absorb light."])
print(index.search("How do planets move?", k=1))
```

## Measured quality

The table compares embeddings alone on five English benchmarks. Both retrieval tests use nDCG@10. The similarity tests use Spearman correlation. Higher is better.

| Dataset | EdgeText v2 | EdgeText v3 | Equal blend | EmbeddingGemma 2 |
| --- | ---: | ---: | ---: | ---: |
| STS-B | 0.7770 | 0.8955 | 0.8962 | 0.8736 |
| SICK-R | 0.6617 | 0.8272 | 0.8244 | 0.8220 |
| BIOSSES | 0.7178 | 0.8592 | 0.8629 | 0.8238 |
| SciFact | 0.4386 | 0.7384 | 0.7595 | 0.8544 |
| NFCorpus | 0.2090 | 0.3906 | 0.4002 | 0.3693 |

The [recorded T4 run](benchmarks/v3/latency3.json) measured median single-query latency of 47.43 ms for v3 and 56.25 ms for EmbeddingGemma 2. Mobile performance remains unmeasured. See [benchmark details](benchmarks/v3/README.md) for uncertainty, training overlap and the separate keyword experiments.

## Project layout

| Path | Contents |
| --- | --- |
| [src/edgesense](src/edgesense) | Python API, encoder modules, learned heads, search and asset download |
| [src/edgesense/weights](src/edgesense/weights) | Original backbone, tokenizer and trained heads |
| [experiments/v1](experiments/v1) | From-scratch training, learned embeddings and first ONNX exports |
| [experiments/v2](experiments/v2) | Directional gates, quantization, C++ kernels and CPU tests |
| [experiments/v3](experiments/v3) | Feature extraction, head training, evaluation and replay instructions |
| [benchmarks/v3](benchmarks/v3) | Metrics, logs, comparison intervals and recovery checks |
| [scripts](scripts) | Checkpoint restoration and resumable benchmark replay |
| [tests](tests) | Offline regression tests |

## Verify a checkout

```sh
sha256sum -c SHA256SUMS --quiet
python -m unittest discover -s tests -v
bash scripts/reproduce.sh --prepare-only
```

The last command prepares a fresh run without network or GPU access. Use [the replay guide](experiments/v3/README.md) for full training. The package reads the checkpoint parts directly. Run `python scripts/restore.py` only if you need the original contiguous files for export or the historical scripts.

Project code is covered by the [MIT license](LICENSE). Third-party models and datasets retain their own terms. See [sources and limitations](docs/model-card.md).
