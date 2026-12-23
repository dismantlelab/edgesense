from index import LocalIndex
from test2 import nf_data, nf_scores
from bench import read, metrics, unit
import numpy as np, json, time

_, _, q, d, ids, r = read()
nq, nd, nids, nr = nf_data()
out = {}
for name, qs, docs, docids, rel in [
    ("scifact", q, d, ids, r),
    ("nfcorpus", nq, nd, nids, nr),
]:
    for length in (64, 512):
        idx = LocalIndex("release", 8, length)
        idx.build(docs)
        t = time.perf_counter()
        scores = np.stack([idx.scores(s) for s in qs])
        ms = (time.perf_counter() - t) * 1000 / len(qs)
        assert np.isfinite(scores).all()
        if name == "scifact":
            rec = metrics(0, scores, docids, rel)
            del rec["sts_spearman"]
        else:
            # Compute linear-gain nDCG and recall directly from the ranked index.
            dcg = []
            rr = []
            wt = 1 / np.log2(np.arange(2, 12))
            for top, gold in zip(np.argsort(-scores, axis=1)[:, :10], rel):
                gains = [gold.get(docids[i], 0) for i in top]
                ideal = sorted(gold.values(), reverse=True)[:10]
                dcg.append((wt @ gains) / (wt[: len(ideal)] @ ideal))
                rr.append(sum(x > 0 for x in gains) / len(gold))
            rec = dict(ndcg10=np.mean(dcg).item(), recall10=np.mean(rr).item())
        rec.update(mean_score_ms=ms, vector_bytes=idx.rows.nbytes)
        print(name, length, rec)
        out[name + str(length)] = rec
        json.dump(out, open("index_metrics.json", "w"), indent=2)
