import csv
import json

import pyarrow.parquet as pq


def corpus(folder):
    def records(which):
        return {
            str(e["_id"]): e
            for e in map(json.loads, open(folder + "/" + which + ".jsonl"))
        }

    qs = records("queries")
    docs = records("corpus")
    labels = {}
    for row in csv.DictReader(open(folder + "/test.tsv"), delimiter="\t"):
        labels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return (
        [qs[i]["text"] for i in labels],
        [(x.get("title", "") or "", x["text"]) for x in docs.values()],
        list(docs),
        list(labels.values()),
    )


def sts(split):
    d = pq.read_table("ststrain" if split == "train" else "data/sts" + split)
    return d[0].to_pylist() + d[1].to_pylist(), d[2].to_pylist()


def batches(training=True):
    if training:
        for split in ["train", "validation"]:
            yield split, "sts", sts(split)[0]
        block = next(pq.ParquetFile("triples.parquet").iter_batches(batch_size=3072))
        yield "marcoq", "q", block[0].to_pylist()
        yield (
            "marcod",
            "d",
            [("", t) for t in block[1].to_pylist() + block[2].to_pylist()],
        )
        nq = pq.read_table("data/natural-questions").slice(95000, 1500)
        yield "devq", "q", nq[0].to_pylist()
        yield "devd", "d", [("", s) for s in nq[1].to_pylist()]
    yield "test", "sts", sts("test")[0]
    for folder in ["data", "nf"]:
        q, d, _, _ = corpus(folder)
        yield folder + "q", "q", q
        yield folder + "d", "d", d
