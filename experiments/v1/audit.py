"""Check exact evaluation-pair overlap after tokenization and first-32-token truncation."""

import numpy as np, pyarrow.parquet as pq, json
from tokenizers import Tokenizer
from pathlib import Path

t = Tokenizer.from_file("tokenizer.json")
t.enable_padding(length=64)
t.enable_truncation(max_length=64)
info = {}
s = pq.read_table("data/ststest")
q = pq.read_table("data/natural-questions").slice(95000, 1500)


def encode(d):
    return (
        np.array(
            [x.ids for x in t.encode_batch(d[0].to_pylist() + d[1].to_pylist())],
            np.uint16,
        )
        .reshape(2, -1, 64)
        .transpose(1, 0, 2)
    )


tests = {"sts": encode(s), "nq": encode(q)}


def packed(x):
    return (
        np.ascontiguousarray(x)
        .reshape(len(x), -1)
        .view(np.dtype((np.void, x.shape[1] * x.shape[2] * 2)))
        .ravel()
    )


for p in sorted(Path(".").glob("*.npy")):
    n = (
        32
        if p.stem in ["quora-duplicates", "all-nli", "stackexchange-duplicates"]
        else 64
    )
    a = np.load(p, mmap_mode="r")
    pairs = set(map(bytes, packed(a[:, :, :n])))
    info[p.stem] = {}
    for k, v in tests.items():
        info[p.stem][k] = [
            i
            for i, (u, w) in enumerate(zip(packed(v[:, :, :n]), packed(v[:, ::-1, :n])))
            if bytes(u) in pairs or bytes(w) in pairs
        ]
    del pairs
print(info)
json.dump(info, open("audit.json", "w"), indent=2)
