"""Randomized paired per-query latency. Cache-warm, no model loading or search."""

import os, sys, time, json, random
import numpy as np
from bench import read
from runtime import Text

sys.path.insert(0, "../edge_text_v1/edge")
from embed import EdgeText

_, _, queries, docs, _, _ = read()
v1 = EdgeText("../edge_text_v1/edge")
a = Text("release", "native", 4)
b = Text("release", "native", 8)
c = Text("release")


def v1fast(t):
    ids = v1.tokenizer.encode(t).ids
    return v1.model.run(None, {"input_ids": np.asarray([ids], dtype=np.int64)})[0][0]


fns = dict(
    v1=lambda t: v1.encode(t)[0],
    v1_single=v1fast,
    v2_4=a.one,
    v2_8=b.one,
    v2_onnx=c.one,
)
names = list(fns)
rng = random.Random(723)
out = {}
for task, texts in [("query", queries), ("passage", docs[:300])]:
    result = {n: [] for n in names}
    for j in range(5):
        rng.shuffle(texts)
        for s in texts:
            rng.shuffle(names)
            for n in names:
                t = time.perf_counter_ns()
                x = fns[n](s)
                dt = time.perf_counter_ns() - t
                if j:
                    result[n].append(dt * 1e-6)
    out[task] = {n: np.percentile(xs, [50, 95]).tolist() for n, xs in result.items()}
    print(task, out[task])
json.dump(out, open("interleaved.json", "w"), indent=2)
