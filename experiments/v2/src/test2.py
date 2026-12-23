"""CPU speed, quality and native/ONNX agreement. No training or checkpoint selection."""

import os, json, time, sys, csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from tokenizers import Tokenizer
import torch
from torch.nn.functional import normalize
from runtime import Text
from bench import read, metrics, unit
from dev import roles
from model import load_model

torch.set_num_threads(1)
sys.path.insert(0, "../edge_text_v1/edge")
from embed import EdgeText


def nf_data():
    def load(name):
        return {
            str(x["_id"]): x for x in map(json.loads, open("nf/" + name + ".jsonl"))
        }

    corpus = load("corpus")
    qs = load("queries")
    rel = {}
    for row in csv.DictReader(open("nf/test.tsv"), delimiter="\t"):
        rel.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    keys = [k for k in qs if k in rel]
    return (
        [qs[k]["text"] for k in keys],
        [((v.get("title") or "") + " " + v["text"]).strip() for v in corpus.values()],
        list(corpus),
        [rel[k] for k in keys],
    )


def nf_scores(q, d, docids, rel):
    dcg = []
    rr = []
    rank = np.argsort(-(unit(q) @ unit(d).T), axis=1)[:, :10]
    wt = 1 / np.log2(np.arange(2, 12))
    for top, r in zip(rank, rel):
        gains = [r.get(docids[i], 0) for i in top]
        ideal = sorted(r.values(), reverse=True)[:10]
        dcg.append((wt @ gains) / (wt[: len(ideal)] @ ideal))
        rr.append(sum(x > 0 for x in gains) / len(r))
    return dict(ndcg10=np.mean(dcg).item(), recall10=np.mean(rr).item())


def speed(fn, n=1000):
    res = []
    for i in range(50 + n):
        start = time.perf_counter_ns()
        fn(i)
        end = time.perf_counter_ns()
        if i >= 50:
            res.append((end - start) / 1e6)
    return np.percentile(res, [50, 95]).tolist()


def check(onnx, native, small):
    rng = np.random.default_rng(19)
    errs = []
    for size in (1, 2, 3, 5, 14, 32, 64, 512):
        ids = rng.integers(1, 24576, size=(37, size), dtype=np.int32)
        if size > 3:
            ids[:15, -2:] = 0
        y = onnx.session.run(None, {"input_ids": ids})[0]
        z = np.stack([native.encode_ids(x) for x in ids])
        errs.append(float(np.max(np.abs(y - z))))
        assert np.allclose(y, z, atol=1e-5)
        assert np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-5)
        if size > 3:
            assert np.allclose(native.encode_ids(ids[0, :-2]), z[0], atol=1e-6)
        # Independent unpack and gather reference for 4-bit decoding
        b = small.rows[ids].reshape(len(ids), size, 8, 8)
        x = (
            np.concatenate([b & 15, b >> 4], axis=3)
            .reshape(len(ids), size, 128)
            .astype("f")
            - 7
        )
        g = small.gate[ids].astype("f") * small.gain
        l, r = np.split(g, 2, -1)
        weight = np.ones_like(l)
        weight[:, 1:] += r[:, :-1]
        weight[:, :-1] += l[:, 1:]
        y4 = unit(
            (
                x
                * small.scales[ids, None]
                * np.repeat(weight, 128 // small.groups, axis=2)
            ).sum(1)
        )
        z4 = np.stack([small.encode_ids(x) for x in ids])
        assert np.allclose(y4, z4, atol=1e-5)
    for m in [native, small, onnx]:
        try:
            m.one("  ")
        except ValueError:
            pass
        else:
            raise AssertionError("blank text accepted")
    for x in [[24576], [-1], [0]]:
        try:
            native.encode_ids(x)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid token accepted")
    return max(errs)


@torch.inference_mode()
def main():
    onnx = Text("release")
    native = Text("release", "native")
    small = Text("release", "native", 4)
    old = EdgeText("../edge_text_v1/edge")
    out = {"max_error": check(onnx, native, small)}
    print("agreement", out)
    s, y, q, d, docids, rel = read()
    keep = np.ones(len(y), bool)
    for rec in json.load(open("audit.json")).values():
        keep[rec["sts"]] = False
    if Path("hard.npy").is_file():
        from dev import tokenize

        a = np.load("hard.npy", mmap_mode="r")
        pairs = (
            tokenize(s, 64, "cpu")
            .numpy()
            .astype(np.uint16)
            .reshape(2, -1, 64)
            .transpose(1, 0, 2)
        )
        pairs = set([p.tobytes() for p in pairs] + [p[::-1].tobytes() for p in pairs])
        seen = [
            i
            for i, row in enumerate(a)
            if row[:2].tobytes() in pairs or row[[0, 2]].tobytes() in pairs
        ]
        assert not seen, seen
    nq, nd, ni, nr = nf_data()
    out["nf_size"] = [len(nq), len(nd)]
    out["google_nf"] = nf_scores(np.load("nf/gtq.npy"), np.load("nf/gtd.npy"), ni, nr)
    print(out)
    ids = np.array(onnx.tokenizer.encode(d[0]).ids, np.int32)
    assert ids.shape == (64,)
    docs = [t for triple in roles() for t in triple]
    m = load_model("selected.safetensors")

    def fp(texts):
        enc = onnx.tokenizer
        z = []
        for i in range(0, len(texts), 256):
            rows = [x.ids for x in enc.encode_batch(texts[i : i + 256])]
            a = torch.tensor([r + [0] * (64 - len(r)) for r in rows])
            z.append(m(a).numpy())
        return np.concatenate(z)

    base = fp(s)
    for name, engine in [
        ("v1", old),
        ("v2_fp32", None),
        ("v2_onnx", onnx),
        ("v2_native", native),
        ("v2_small", small),
    ]:
        rec = {}
        if engine:
            one = engine.one if name != "v1" else lambda t: old.encode(t)[0]
            encids = (
                engine.encode_ids
                if name != "v1"
                else lambda x: old.model.run(None, {"input_ids": x[None, :]})[0][0]
            )
            inp = ids if name != "v1" else ids.astype(np.int64)
            rec["query_ms"] = speed(lambda i: one(q[i % len(q)]))
            rec["fixed64_ms"] = speed(lambda i: encids(inp))
            enc = engine.encode
        else:
            enc = fp
        mat = enc(s)
        a, b = np.split(mat, 2)
        rho = float(spearmanr((a * b).sum(1)[keep], np.array(y)[keep]).statistic)
        rec["sci"] = metrics(rho, enc(q) @ enc(d).T, docids, rel)
        rec["nf"] = nf_scores(enc(nq), enc(nd), ni, nr)
        if name != "v1":
            rec["cos_fp32"] = float((base * mat).sum(1).mean())
        tri = enc(docs).reshape(-1, 3, mat.shape[1])
        gap = (tri[:, 0] * (tri[:, 1] - tri[:, 2])).sum(1)
        rec["role_pref"] = float((gap > 1e-6).mean() + 0.5 * (abs(gap) <= 1e-6).mean())
        rec["swapped_cos"] = float((tri[:, 1] * tri[:, 2]).sum(1).mean())
        print(name, rec, flush=True)
        out[name] = rec
        json.dump(out, open("results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
