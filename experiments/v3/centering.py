"""Optional corpus centering for equal-weight retrieval. Fits without test labels."""

import json
from pathlib import Path

import numpy as np


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class CorpusIndex:
    """Use with EdgeText(equal=True). Keep one center for each indexed corpus."""

    def __init__(self, documents, alpha=None):
        x = np.asarray(documents, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 2048 or not len(x):
            raise ValueError("Expected a nonempty 2048-dimensional document matrix")
        if alpha is None:
            path = Path("adapt3.json")
            alpha = json.loads(path.read_text())["alpha"]
        self.offset = float(alpha) * x.mean(0)
        self.docs = self.transform(x)

    def transform(self, vectors):
        blocks = np.split(
            np.asarray(vectors, dtype=np.float32) - self.offset, 2, axis=-1
        )
        return np.concatenate([_unit(b) for b in blocks], axis=-1) / np.float32(
            np.sqrt(2.0)
        )

    def search(self, queries):
        return self.transform(queries) @ self.docs.T


if __name__ == "__main__":
    import pyarrow.parquet as pq
    from evaluate import corpus, ranks, vec

    from edgesense.lexical import Lexical, blend

    def vectors(name):
        return [vec("equal", name + t, "retrieval") for t in ("q", "d")]

    def mrr(scores):
        ranks_ = 1 + (scores > scores.diagonal()[:, None]).sum(1)
        return float(np.mean(1 / ranks_))

    def lexical(queries, documents):
        idx = Lexical(documents)
        return np.stack([idx.score(text) for text in queries])

    q, d = vectors("dev")
    table = pq.read_table("data/natural-questions").slice(95000, 1500)
    sparse = lexical(table[0].to_pylist(), [("", s) for s in table[1].to_pylist()])
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    vals = [mrr(CorpusIndex(d, a).search(q)) for a in alphas]
    alpha = alphas[int(np.argmax(vals))]
    dense = CorpusIndex(d, alpha).search(q)
    grid = [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]
    mix = [mrr(blend(dense, sparse, w)) for w in grid]
    weight = grid[int(np.argmax(mix))]
    base = q @ d.T
    eq_mix = [mrr(blend(base, sparse, w)) for w in grid]
    eq_weight = grid[int(np.argmax(eq_mix))]
    out = dict(
        equal_weight=eq_weight,
        equal_dev_mrr=eq_mix,
        alpha=alpha,
        grid=alphas,
        dev_mrr=vals,
        weight=weight,
        keyword_grid=grid,
        keyword_dev_mrr=mix,
    )
    print("Validation", out, flush=True)
    rng = np.random.default_rng(73)
    for name in ("data", "nf"):
        query, docs, ids, rel = corpus(name)
        q, d = vectors(name)
        sparse = lexical(query, docs)
        dense = CorpusIndex(d, alpha).search(q)
        out[name] = {}
        rows = {}
        base = q @ d.T
        for key, scores in [
            ("equal", base),
            ("equal_bm25", blend(base, sparse, eq_weight)),
            ("adapt", dense),
            ("adapt_bm25", blend(dense, sparse, weight)),
        ]:
            r = ranks(scores, ids, rel)
            rows[key] = r[:, 0]
            a, b = r.mean(0)
            out[name][key] = dict(ndcg10=float(a), recall10=float(b))
        ix = rng.integers(len(q), size=(1000, len(q)))
        for key in ("equal_bm25", "adapt", "adapt_bm25"):
            delta = (rows[key] - rows["equal"])[ix].mean(1)
            out[name][key]["ci_vs_equal"] = np.percentile(delta, [2.5, 97.5]).tolist()
        print(name, out[name], flush=True)
    Path("adapt3.json").write_text(json.dumps(out, indent=2))
