import os

os.environ.update(RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json, time
from pathlib import Path
from embed import EdgeText
from search import Search, fuse
from bench import evaluate, read, metrics
import numpy as np


def check(name):
    from export import export
    from encoder import Encoder
    import torch
    from safetensors.torch import load_file

    export(name)
    import shutil

    for f in ["embed.py", "search.py"]:
        shutil.copy(f, "edge/")
    e = EdgeText("edge")
    m = Encoder(0)
    m.load_state_dict(load_file(name + ".safetensors"))
    m.eval().cuda()
    s, y, q, d, docids, rel = read()

    def fp(texts, task):
        with torch.inference_mode():
            out = []
            for i in range(0, len(texts), 256):
                x = e.tokenizer.encode_batch(texts[i : i + 256])
                ids = torch.tensor([z.ids for z in x], device="cuda")
                out.append(m(ids).cpu().numpy())
            return np.vstack(out)

    evaluate(fp, [192, 128, 64], "fp32")
    evaluate(lambda texts, task: e.encode(texts), [192, 128, 64], "int8")
    cos = (fp(s, "sts") * e.encode(s)).sum(1)
    print("parity", cos.mean(), cos.min())
    assert cos.min() > 0.99
    assert np.allclose(e.encode(s[0]), e.encode(s[:8])[0], atol=1e-5)
    for dim in (64, 128, 192):
        assert np.allclose(
            np.linalg.norm(EdgeText("edge", dim).encode(q[:12]), axis=1), 1, atol=1e-5
        )
    extra = {"mean_cosine": float(cos.mean()), "min_cosine": float(cos.min())}
    full = EdgeText("edge", limit=512)
    idx = Search(d, full)
    dense = full.encode(q) @ idx.vectors.T
    lex = np.vstack([idx.lexical(x) for x in q])
    for key, scores in [
        ("dense512", dense),
        ("bm25", lex),
        ("hybrid512", fuse(lex, dense)),
    ]:
        r = metrics(0, scores, docids, rel)
        del r["sts_spearman"]
        extra[key] = r
        print(key, r)
    inputs = [e.tokenizer.encode(x).ids for x in q]

    def speed(fn):
        dt = []
        for i in range(1050):
            start = time.perf_counter_ns()
            fn(i % len(q))
            end = time.perf_counter_ns()
            if i >= 50:
                dt.append((end - start) / 1e6)
        return dict(zip(("p50_ms", "p95_ms"), np.percentile(dt, [50, 95]).tolist()))

    extra["cpu_single_text"] = speed(lambda i: e.encode(q[i]))
    extra["median_input_tokens"] = float(np.median([len(x) for x in inputs]))
    ids = np.array([e.tokenizer.encode(d[0]).ids], dtype=np.int64)
    extra["graph_tokens"] = int(ids.size)
    extra["cpu_graph"] = speed(lambda i: e.model.run(None, {"input_ids": ids}))
    print(extra)
    json.dump(extra, open("edge_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    check(sys.argv[1])
