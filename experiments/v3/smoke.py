"""Validate deployed encoder outputs against the cached evaluation vectors."""

import numpy as np
from corpora import corpus, sts
from evaluate import vec

from edgesense import EdgeText

for k in ("solo", "equal", "v3"):
    m = EdgeText(folder=".", independent=k == "solo", equal=k == "equal")
    s = sts("test")[0]
    q, d, _, _ = corpus("data")
    for label, split, task, fn in [
        ("similarity", "test", "sts", lambda: m.encode(s[:8])),
        ("queries", "dataq", "retrieval", lambda: m.query(q[:8])),
        (
            "documents",
            "datad",
            "retrieval",
            lambda: m.documents([p[1] for p in d[:8]], [p[0] for p in d[:8]]),
        ),
    ]:
        z = fn()
        ref = vec(k, split, task)[:8]
        cosine = (z * ref).sum(1)
        assert np.isfinite(z).all() and abs(np.linalg.norm(z, axis=1) - 1).max() < 1e-5
        print(k, label, z.shape, "minimum cosine", float(cosine.min()), flush=True)
        assert cosine.min() > 0.995
    docs = [
        "A falling object accelerates under gravity.",
        "The planet follows an elliptical path around the Sun.",
        "Plants use light to make sugars.",
    ]
    distances = m.documents(docs) @ m.query("What shape is a planetary orbit?")[0]
    print(k, "demo scores", distances, flush=True)
    assert distances.argmax() == 1
    try:
        m.encode("  ")
    except ValueError:
        pass
    else:
        raise AssertionError("Blank input accepted")
    m = None
