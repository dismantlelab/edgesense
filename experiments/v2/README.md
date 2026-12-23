# EdgeText v2 | Training kit

Read REPORT.md for experiment design, speed, quality, costs and limitations. The inference-only release is in runtime/. This kit can regenerate it from the shared v2 checkpoint without a GPU.

## Export the selected checkpoint

From this folder, use a clean Python environment with NumPy, PyTorch, ONNX, ONNX Runtime, safetensors and tokenizers.

```sh
cp baseline/tokenizer.json .
python ../../scripts/restore.py --v2-only
PYTHONPATH=src python src/convert.py ../../src/edgesense/weights/selected.safetensors
cp src/index.py src/fast.py release/
python release/runtime.py
```

For the optional native backends, run this command inside release.

```sh
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=fast edge_kernel.cpp -o libedge.so
```

The native Python binding works on Linux with a compatible compiler. See INFERENCE.md for deployment details. All delivered weights originate in this project. The reference model is excluded.

## Recreate the experiments

From a Linux environment with CUDA, a C++17 compiler, bash, curl and sha256sum, install a compatible CUDA-enabled PyTorch build. See baseline/train-requirements.txt for versions on the remote. The recorded run used Python 3.13.18 and a Tesla T4.

```sh
python -m pip install -r baseline/train-requirements.txt
bash reproduce.sh
```

For training and export without downloading the reference model, use `bash reproduce.sh --train-only`. The script creates a fresh experiment folder, fetches research datasets and checks file hashes. It uses the bundled v1 tokenizer and v1 weights for initialization. Training uses finite subsets and stochastic sampling with replacement. If public sources change, hashes will fail. Results can vary by environment. Individual stages were run on the T4 host. The consolidated clean-run script was syntax-checked and has not been replayed in full.

- The shared selected.safetensors in ../../src/edgesense/weights contains the selected 128-dimensional v2 model at step 2,400. Optimizer state is omitted.
- baseline holds the tokenizer and preparation code. The script reads the v1 checkpoint and ONNX export from ../v1.
- src contains training, export, runtime and evaluation code. The 4-bit variant stores content rows in packed nibbles and the small gate table in INT8.
- measurements contains raw run data. Latency arrays give median and p95, in milliseconds. Use matched.json for the PyTorch comparison and interleaved.json for CPU deployment. The SciFact and STS-B Google scores were retained from the original v1 comparison. NFCorpus and speed were measured in this round.
- The repository manifest covers the bundled artifacts. Run sha256sum -c SHA256SUMS at the repository root.

The scripts use relative paths within each fresh experiment. Run them through reproduce.sh unless using the standalone export instructions above.
