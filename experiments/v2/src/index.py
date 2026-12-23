"""Optional collection-specific embedding weights and 128 bytes per stored vector."""

import numpy as np
from runtime import Text


class LocalIndex:
    def __init__(self, folder=None, bits=8, limit=64):
        self.encoder = Text(folder, backend="native", bits=bits, limit=limit)
        self.base = self.encoder.scales.copy()
        self.rows = None

    def adapt(self, docs):
        # Use only unlabeled corpus document frequencies. Neither queries nor relevance labels
        # are needed. Rebuild the index whenever the weighting changes.
        tok = self.encoder.tokenizer
        df = np.zeros(len(self.base), dtype=np.float32)
        for text in docs:
            ids = tok.encode(text).ids
            if not ids or not any(ids):
                raise ValueError("Empty document")
            df[list(set(ids))] += 1
        weight = np.log((len(docs) + 1) / (1 + df)) + 1
        self.encoder.scales[:] = self.base * np.sqrt(weight)
        self.rows = None

    def build(self, docs, adapt=True):
        if not docs:
            raise ValueError("No documents")
        if adapt:
            self.adapt(docs)
        else:
            self.encoder.scales[:] = self.base
        vecs = self.encoder.encode(docs)
        # A fixed quantization grid for L2-normalized vectors. One-byte components.
        self.rows = np.rint(vecs * 127).clip(-127, 127).astype(np.int8)
        return self

    def scores(self, query):
        if self.rows is None:
            raise RuntimeError("Build the index first")
        q = self.encoder.one(query)
        return np.einsum("ij,j->i", self.rows, q, dtype=np.float32) / 127

    def top(self, query, k=10):
        if k < 1:
            raise ValueError("k must be positive")
        s = self.scores(query)
        ids = np.argpartition(-s, min(len(s), k) - 1)[:k]
        return [(int(i), float(s[i])) for i in ids[np.argsort(-s[ids])]]
