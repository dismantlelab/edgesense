import requests, pyarrow.parquet as pq, os
import numpy as np
from tokenizers import Tokenizer
from pathlib import Path

base = "sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1"
url = "https://huggingface.co/datasets/" + base + "/resolve/main/"
if not Path("triples.parquet").exists():
    files = requests.get("https://huggingface.co/api/datasets/" + base).json()[
        "siblings"
    ]
    key = next(
        x["rfilename"] for x in files if x["rfilename"].startswith("triplet-hard/")
    )
    print(key)
    with requests.get(url + key, stream=True, timeout=90) as r:
        r.raise_for_status()
        with open("triples.part", "wb") as f:
            for block in r.iter_content(1048576):
                f.write(block)
    os.rename("triples.part", "triples.parquet")
p = pq.ParquetFile("triples.parquet")
print(
    p.schema.names, p.metadata.num_rows, str(next(p.iter_batches(1)).to_pylist())[:120]
)
t = Tokenizer.from_file("tokenizer.json")
t.enable_padding(length=64)
t.enable_truncation(max_length=64)
N = 120000
a = np.empty((N, 3, 64), np.uint16)
i = 0
for b in p.iter_batches(1024):
    n = min(len(b), N - i)
    for j in range(3):
        enc = t.encode_batch_fast([s[:420] for s in b[j].slice(0, n).to_pylist()])
        a[i : i + n, j] = [e.ids for e in enc]
    i += n
    if i >= N:
        break
    if i % 16384 == 0:
        print(i)
a = a[:i]
a = a[(a[:, :, 1] != 0).all(1) & (a[:, 1] != a[:, 2]).any(1)]
print(a.shape)
np.save("hard.tmp.npy", a)
os.rename("hard.tmp.npy", "hard.npy")
