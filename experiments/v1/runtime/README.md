# EdgeText 192  ·  English text embeddings

A research checkpoint for offline sentence similarity and search over short English texts. Built from random weights and a custom tokenizer on one NVIDIA Tesla T4. There are no Google weights in this download.

## Run on CPU

Unpack the inference folder. From that directory, use Python 3.11–3.13 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python embed.py
python search.py
```

After installation, inference works offline. The optional hybrid example uses Python's SQLite build with FTS5 support. The core embedding model only needs NumPy, ONNX Runtime and Tokenizers.

```python
from embed import EdgeText
import numpy as np

model = EdgeText(dim=192, limit=64)
docs = ["A physician treats patients in the hospital.",
        "The train departs from the station.",
        "A kitten sleeps on a sofa."]
vectors = model.encode(docs)
question = model.encode("Where does a doctor work?")[0]
scores = vectors @ question
print(docs[int(np.argmax(scores))])
```

The first document ranked highest in the remote CPU smoke test. The cosine score was 0.442. Scores rank candidates and do not represent calibrated probabilities.

## Pick an artifact for a device

| File | Dimensions | Graph size | Graph and tokenizer | Float32 per indexed vector |
|---|---:|---:|---:|---:|
| edge.onnx | 192 | 4.82 MB | 5.55 MB | 768 bytes |
| edge128.onnx | 128 | 3.24 MB | 3.98 MB | 512 bytes |
| edge64.onnx | 64 | 1.67 MB | 2.41 MB | 256 bytes |

The full package includes all three alternatives. Ship one graph and tokenizer.json. For the smallest package, copy the chosen graph into a separate directory as edge.onnx, copy tokenizer.json beside it and pass that directory and the matching dimension to EdgeText. For example, use EdgeText("small", dim=128) with the 128-dimensional graph. Using dim=128 alone with the original graph only shrinks stored vectors. All three return normalized prefixes of the same trained space. Keep one consistent dimension and tokenizer across the index and the queries.

**Mobile contract.** Use a runtime that can load ONNX opset 17, IR version 9. Load the supplied tokenizer JSON with a compatible Hugging Face Tokenizers implementation. Feed plain text with no prompt or added special tokens. Apply right truncation and pad with ID 0. The graph takes input_ids, an int64 array of shape [batch, tokens]. The output embedding is float32 with shape [batch, dimensions]. Reject empty or padding-only inputs. Normalize again if shortening the output. Use dot product for cosine ranking. Graph size excludes the inference runtime, tokenizer library, working buffers and search index.

**Longer passages.** Set limit=512 to pool up to 512 tokens. Training used 32 or 64 tokens on each side. The model has no positions and can pool more tokens, although longer inputs can dilute individual details. For offline document search, search.py combines SQLite FTS5 BM25 with cosine similarity. It indexes full documents for the lexical part and uses in-memory arrays for vector search. This is intended for small collections.

**Important limitations.** This is a bag of learned subwords. Reordering the same tokens produces the same vector. Negation, role reversals, multilingual content, rare names, numbers and code are weak spots. Lowercasing and accent stripping can merge different terms. The tokenizer, embeddings and scores are independent of EmbeddingGemma 2. Re-embed existing indexes when switching models. No physical phone, Android runtime, power consumption or peak mobile RAM was tested.
