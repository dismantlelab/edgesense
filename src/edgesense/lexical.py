"""Optional document index. Calibrate lexical weight on Natural Questions validation only."""

import re
import sqlite3

import numpy as np


class Lexical:
    def __init__(self, docs):
        self.n = len(docs)
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(title, body, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO docs(rowid,title,body) VALUES(?,?,?)",
            ((i + 1, a, b) for i, (a, b) in enumerate(docs)),
        )

    def score(self, text):
        terms = list(dict.fromkeys(re.findall(r"\w+", text.lower())))[:80]
        r = np.zeros(self.n, "f")
        if terms:
            pattern = " OR ".join('"' + w + '"' for w in terms)
            for i, v in self.db.execute(
                "select rowid, bm25(docs,2.0,1.0) from docs where docs match ?",
                (pattern,),
            ):
                r[i - 1] = -v
        return r


def scale(x):
    return (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), 1e-6)


def blend(dense, bm25, weight):
    return (1 - weight) * scale(dense) + weight * scale(bm25)
