# EdgeText v2 | Offline English embeddings

For a small deployment, use the native 4-bit weights. For a Python demo without a compiler, use ONNX. All variants return 128-dimensional unit vectors. Use the same model, tokenizer, input length and precision for both documents and queries. Rebuild indexes created with v1.

## Native 4-bit quick start

From this directory on Linux, use Python, a C++17 compiler and these commands. Inference needs no network once dependencies are installed.

```sh
python -m pip install numpy tokenizers
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=fast edge_kernel.cpp -o libedge.so
python - <<'PY'
from runtime import Text
m = Text(backend="native", bits=4)
docs = ["A physician works at the hospital.", "A pilot lands an aircraft."]
q = m.one("Where can a patient see a doctor?")
print(docs[(m.encode(docs) @ q).argmax()])
PY
```

## ONNX quick start

```sh
python -m pip install numpy tokenizers onnxruntime
python runtime.py
```

| Deployment | Model | Model bytes | With tokenizer |
|---|---|---:|---:|
| Native 4-bit content, INT8 gates | edge4.npz | 1,721,310 | 2.46 MB |
| Native INT8 | edge8.npz | 3,294,174 | 4.03 MB |
| ONNX INT8 | edge128.onnx | 3,294,382 | 4.03 MB |

Ship one variant, runtime.py and tokenizer.json. Native inference also needs the compiled kernel. Sizes use decimal MB and exclude libraries, working buffers and indexes. The compact variant packs two signed values per byte, with a float scale for each vocabulary row. The small amount of directional data remains INT8. The 4-bit option prioritizes storage. The two native options were nearly tied on query speed.

## Device integration

The ONNX model uses opset 17 and IR 9. Pass an int32 matrix named input_ids with shape [batch, length]. The float32 output embedding has shape [batch, 128]. Use the supplied tokenizer with no extra prompts or boundary tokens. Right-pad shorter inputs with ID 0. Reject blank text and out-of-range IDs. Default truncation is 64 tokens. Longer inputs work mechanically but can dilute information.

The C++17 kernel exposes encode128 for use with token IDs and contiguous table buffers. Treat the pointers as borrowed for the duration of each call. The rows, scales, gate and gain arrays in the NPZ match the loader in runtime.py. Its Python binding uses ctypes. A mobile app needs its own tokenizer binding, table loader and build for the target ABI. The Linux build and the ONNX graph were tested on a remote Xeon CPU. No Android APK, physical handset test or power measurement is included.

## Optional search helpers

- For indexing many English documents, fast.py offers CachedText with a bounded, in-memory vocabulary cache. It can keep up to 4,096 individual strings per instance. Call clear_cache() or use Text for sensitive inputs. It falls back to the original tokenizer for non-ASCII text, special-token syntax and uncommon cases. It is most useful on long inputs with repeated terms.
- LocalIndex in index.py computes document frequency from your own unlabeled collection, changes the weight of each token, and stores 128 bytes of INT8 vector data per document. It keeps vectors in RAM and performs an exhaustive scan. Rebuild after modifying the corpus. The raw text and metadata stay with your application.

```python
from index import LocalIndex
docs = ["Battery level is low.", "The train is delayed.", "The phone needs charging."]
index = LocalIndex(bits=8).build(docs)
for doc_id, score in index.top("battery charging", k=2):
    print(round(score, 3), docs[doc_id])
```

This is an English research model for similarity and retrieval. Nearby tokens affect one another. It can still miss negation, distant relationships or rare terminology. No claim of general language understanding, equivalence to Google embeddings or production certification is made.
