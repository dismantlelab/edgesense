# EdgeText 192  ·  Training and weights

Read MODEL_CARD.md for the comparison, training sources and limitations. The results directory contains the measured logs and JSON metrics. The trained 4,755,840-parameter FP32 checkpoint is in weights/qa.safetensors. This checkpoint contains model tensors only. Training can continue with a fresh optimizer.

## Use the existing checkpoint

First run `python ../../scripts/restore.py --v1-only` from this folder. This reconstructs the original weights from the checked-in parts and verifies their checksum.

From this directory in a clean Python environment, install PyTorch for your system plus safetensors, NumPy, ONNX, ONNX Runtime and tokenizers. No training data is required to export the checkpoint.

```sh
python export.py weights/qa
python compact.py
cp embed.py search.py edge/
python edge/embed.py
```

To load in PyTorch, use this model configuration.

```python
from encoder import Encoder
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

m = Encoder(depth=0)
m.load_state_dict(load_file("weights/qa.safetensors"))
m.eval()
tok = Tokenizer.from_file("tokenizer.json")
tok.enable_truncation(max_length=64)
tok.enable_padding(pad_id=0, pad_token="[PAD]")
batch = tok.encode_batch(["A physician treats patients.", "A doctor at work."])
with torch.inference_mode():
    vectors = m(torch.tensor([item.ids for item in batch]))
    print((vectors[0] @ vectors[1]).item())
```

## Reproduce the experiments on a CUDA machine

Use a fresh copy of this directory. The measured setup was Python 3.13.18, PyTorch 2.14.1+cu130, a Tesla T4 and two host CPU cores. Install the appropriate CUDA-enabled PyTorch build first. The dependency list records key versions from the remote session. Shell scripts require bash and standard Linux utilities.

```sh
python -m pip install -r train-requirements.txt
bash reproduce.sh
bash compare.sh
```

The first script downloads public training and evaluation data, verifies source hashes, prepares arrays, runs both pilots and trains the four-stage model. It also checks the test split for overlap, evaluates the selected model, exports ONNX and builds shorter variants. The second script optionally downloads the Google reference checkpoint and runs its text tower on the same benchmarks. It requires the prepared data and audit.json. No authentication token is included or required for the public datasets used in this run. The scripts stop on changed dataset or reference weight hashes.

The vocabulary is bundled for reproducibility. To train a new one, start in a fresh training directory without tokenizer.json or cached arrays. prepare.py will then train the tokenizer and encode the data. A new tokenizer changes token IDs and requires matching new weights. Reruns can vary with GPU kernels, dependency changes and tokenizer training.

For evaluation of the supplied weights alone, run fetch.py, verify DATA_SHA256SUMS, run prepare.py and audit.py, then run `python evaluate_edge.py weights/qa`. The selection script expects model stems, for example `python select_model.py weights/qa`. Training logs in the working directory are append-only. Keep the results directory as the record of the original run.

## Files

- encoder.py and train.py implement both candidate architectures and multi-prefix contrastive training.
- fetch.py, prepare.py and audit.py download, encode and check the data.
- select_model.py implements NQ development retrieval and STS-B validation.
- bench.py and reference.py implement the benchmark and the independent Google comparison.
- export.py, compact.py and evaluate_edge.py build and validate the edge artifacts.
- embed.py and search.py implement offline inference and optional SQLite hybrid retrieval.

Source files were formatted after the experiments and checked for identical Python syntax trees. The consolidated shell scripts reproduce the commands used across the remote runs. The complete clean-environment script sequence was not run a second time.
