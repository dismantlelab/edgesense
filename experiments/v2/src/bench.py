import csv, json, sys, time, math
import numpy as np, pyarrow.parquet as pq
from scipy.stats import spearmanr


def records(key):
    return {str(x["_id"]): x for x in map(json.loads, open("data/" + key + ".jsonl"))}


def read():
    data = pq.read_table("data/ststest").to_pydict()
    corpus = records("corpus")
    queries = records("queries")
    rel = {}
    for row in csv.DictReader(open("data/test.tsv"), delimiter="\t"):
        if int(row["score"]) > 0:
            rel.setdefault(row["query-id"], set()).add(row["corpus-id"])
    docs = [v["title"] + " " + v["text"] for v in corpus.values()]
    return (
        data["sentence1"] + data["sentence2"],
        data["score"],
        [queries[q]["text"] for q in rel],
        docs,
        list(corpus),
        list(rel.values()),
    )


def metrics(sim, score, docids, rel):
    ndcg = []
    recall = []
    rr = []
    for row, gold in zip(score, rel):
        top = np.argsort(-row)[:10]
        hits = np.array([docids[i] in gold for i in top])
        dis = 1 / np.log2(np.arange(2, 12))
        ndcg.append((hits * dis).sum() / dis[: len(gold)].sum())
        recall.append(hits.sum() / len(gold))
        rr.append(1 / (1 + hits.argmax()) if hits.any() else 0)
    return {
        k: round(float(v), 5)
        for k, v in zip(
            ["sts_spearman", "ndcg10", "recall10", "mrr10"],
            [sim, np.mean(ndcg), np.mean(recall), np.mean(rr)],
        )
    }


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)


def evaluate(encode, dims, name):
    s, y, q, d, docids, rel = read()
    print("STS,queries,documents", len(y), len(q), len(d))
    v = encode(s, "sts")
    u = encode(q, "q")
    w = encode(d, "d")
    assert all(np.isfinite(x).all() for x in (u, v, w))
    res = {}
    for n in dims:
        a, b = np.split(unit(v[:, :n]), 2)
        sim = spearmanr((a * b).sum(1), y).statistic
        res[n] = metrics(sim, unit(u[:, :n]) @ unit(w[:, :n]).T, docids, rel)
        keep = np.ones(len(y), bool)
        for rec in json.load(open("audit.json")).values():
            keep[rec["sts"]] = False
        res[n]["sts_filtered"] = round(
            float(spearmanr((a * b).sum(1)[keep], np.array(y)[keep]).statistic), 5
        )
        print(name, n, res[n])
    json.dump(res, open(name + ".json", "w"), indent=2)


if __name__ == "__main__":
    from sklearn.feature_extraction.text import TfidfVectorizer

    s, y, q, d, docids, rel = read()
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(d)
    a, b = vec.transform(s[: len(y)]), vec.transform(s[len(y) :])
    sim = spearmanr(np.asarray(a.multiply(b).sum(1)).ravel(), y).statistic
    res = metrics(sim, (vec.transform(q) @ vec.transform(d).T).toarray(), docids, rel)
    print("tfidf", res)
    json.dump(res, open("tfidf.json", "w"))
