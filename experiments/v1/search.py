"""Optional offline hybrid search for small personal collections."""

import re, sqlite3
import numpy as np
from embed import EdgeText


class Search:
    def __init__(self, docs, encoder):
        self.docs = list(docs)
        self.encoder = encoder
        self.vectors = encoder.encode(self.docs)
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(body, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO docs(rowid,body) VALUES (?,?)", enumerate(self.docs, 1)
        )

    def lexical(self, q):
        tokens = list(dict.fromkeys(re.findall(r"\w+", q.lower())))[:64]
        scores = np.zeros(len(self.docs), dtype=np.float32)
        if tokens:
            match = " OR ".join('"' + x + '"' for x in tokens)
            for row, score in self.db.execute(
                "SELECT rowid,bm25(docs) FROM docs WHERE docs MATCH ?", (match,)
            ):
                scores[row - 1] = -score
        return scores

    def search(self, q, k=5):
        a = self.lexical(q)
        b = self.vectors @ self.encoder.encode(q)[0]
        scores = fuse(a, b)
        return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:k]]


def fuse(a, b):
    return a / np.maximum(a.max(axis=-1, keepdims=True), 1.0e-6) + 0.65 * b


if __name__ == "__main__":
    docs = [
        "A low battery can cause unexpected shutdowns.",
        "Swipe up to close the app.",
        "An update fixes a camera bug.",
    ]
    search = Search(docs, EdgeText(limit=512))
    for i, score in search.search(
        "Why does my phone shut down when the battery is low?"
    ):
        print(f"{score:.3f}  {docs[i]}")
