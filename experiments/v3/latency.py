"""Batch-one query timing. Use an otherwise idle CUDA device."""

import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from corpora import corpus

from edgesense import EdgeText
from edgesense.towers import Tower


def run(key, texts):
    if key == "google":
        m = Tower("google")
        encode = lambda x: m.encode([x], "q")
    elif key == "edge":
        m = Tower("edge")
        encode = lambda x: m.encode([x], "q")
    else:
        m = EdgeText(folder=".", equal=(key == "equal"))
        encode = m.query
    elapsed = []
    for i, query in enumerate(texts):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        v = encode(query)
        torch.cuda.synchronize()
        if i >= 12:
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        assert v.ndim == 2 and np.isfinite(v).all()
    return dict(
        n=len(elapsed),
        p50_ms=median(elapsed),
        p95_ms=float(np.percentile(elapsed, 95)),
        dims=int(v.shape[1]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    queries = corpus("data")[0] + corpus("nf")[0]
    rng = np.random.default_rng(263)
    items = [queries[i] for i in rng.choice(len(queries), 112, replace=False)]
    res = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        warmup=12,
        measured=100,
        batch=1,
        median_chars=median(list(map(len, items[12:]))),
    )
    for key in ["edge", "v3", "equal", "google"]:
        torch.cuda.empty_cache()
        res[key] = run(key, items)
        print(key, res[key], flush=True)
    Path("latency3.json").write_text(json.dumps(res, indent=2))
