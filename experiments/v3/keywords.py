import numpy as np

from edgesense.lexical import Lexical, blend

if __name__ == "__main__":
    import json

    import pyarrow.parquet as pq
    from evaluate import corpus, ranks, vec

    nq = pq.read_table("data/natural-questions").slice(95000, 1500)
    q = nq[0].to_pylist()
    docs = [("", s) for s in nq[1].to_pylist()]
    lex = Lexical(docs)
    sparse = np.stack([lex.score(s) for s in q])
    sims = vec("v3", "devq", "retrieval") @ vec("v3", "devd", "retrieval").T

    def score(w):
        z = blend(sims, sparse, w)
        return float((1.0 / (1 + (z > z.diagonal()[:, None]).sum(1))).mean())

    weights = [0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.20, 0.30, 0.4, 0.5, 0.65, 0.8, 1.0]
    r = [score(w) for w in weights]
    weight = weights[np.argmax(r)]
    res = {"weight": weight, "grid": weights, "dev_mrr": r}
    print("selected", res, flush=True)
    for data in ["data", "nf"]:
        q, d, ids, rel = corpus(data)
        lex = Lexical(d)
        sparse = np.stack([lex.score(s) for s in q])
        res[data] = {}
        for k in ["v3", "google"]:
            dense = vec(k, data + "q", "retrieval") @ vec(k, data + "d", "retrieval").T
            res[data][k] = (
                ranks(blend(dense, sparse, weight), ids, rel).mean(0).tolist()
            )
        res[data]["bm25"] = ranks(sparse, ids, rel).mean(0).tolist()
        print(data, res[data], flush=True)
    json.dump(res, open("hybrid3.json", "w"), indent=2)
