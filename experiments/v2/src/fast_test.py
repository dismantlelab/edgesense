from fast import CachedText
from runtime import Text
from test2 import nf_data
from bench import read
import numpy as np, time, random, json

s, _, q, d, _, _ = read()
nq, nd, _, _ = nf_data()
m = CachedText("release")
data = (
    s
    + q
    + d
    + nq
    + nd
    + [
        "",
        "hello.",
        "A 1.25 a_1",
        "a\tb\nc",
        "why's it here?",
        "é",
        "[PAD] cat",
        "a" * 180,
    ]
)
for i, text in enumerate(data):
    assert m.ids(text) == m.tokenizer.encode(text).ids, i
print("Exact", len(data))
res = {"exact": len(data)}
for name, texts in [("queries", q + nq), ("docs", d[:300] + nd[:300])]:
    rng = random.Random(3482)
    rng.shuffle(texts)
    b = Text("release", "native", 4)
    m = CachedText("release")
    base = []
    cached = []
    for t in texts:
        for j in rng.sample([0, 1], 2):
            engine, arr = (m, cached) if j else (b, base)
            t0 = time.perf_counter_ns()
            v = engine.one(t)
            arr.append((time.perf_counter_ns() - t0) * 1e-6)
    res[name] = {
        "uncached": np.percentile(base, [50, 95]).tolist(),
        "cached": np.percentile(cached, [50, 95]).tolist(),
        "entries": m.lookup.cache_info().currsize,
    }
    print(name, res[name])
json.dump(res, open("cache.json", "w"), indent=2)
