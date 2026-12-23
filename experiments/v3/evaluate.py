import json

import numpy as np
import torch
from corpora import corpus, sts
from extra import extra
from safetensors.torch import load_file
from scipy.stats import spearmanr

from edgesense.heads import Metric

torch.set_num_threads(1)


def cache(key, split):
    return np.load("cache/" + key + "_" + split + ".npy")


def head(name):
    model = Metric()
    model.load_state_dict(load_file(name + ".safetensors"))
    return model.eval()


@torch.inference_mode()
def vec(key, split, mode):
    if key in ["mx", "e5", "edge", "google"]:
        return cache(key, split)
    if key == "solo":
        from edgesense.heads import Solo

        m = Solo()
        m.load_state_dict(load_file("solo_" + mode + ".safetensors"))
        return m.eval()(torch.from_numpy(cache("edge", split))).numpy()
    a, b, c = [cache(k, split) for k in ["mx", "e5", "edge"]]
    if key == "equal":
        return np.concatenate([a, b], 1) / np.sqrt(2.0)
    feat = torch.from_numpy(np.concatenate([a, b, c], 1))
    return head(mode)(feat).numpy()


def ranks(sim, ids, rel):
    out = []
    for scores, gold in zip(sim, rel):
        top = np.argsort(-scores)[:10]
        w = 1 / np.log2(np.arange(2, 12))
        gains = np.array([gold.get(ids[i], 0) for i in top])
        ideal = sorted(gold.values(), reverse=True)[:10]
        out.append(
            [
                (gains @ w) / (w[: len(ideal)] @ ideal),
                np.count_nonzero(gains) / len(gold),
            ]
        )
    return np.array(out)


def sim_data(name):
    if name == "test":
        return sts("test")
    return extra(name)


def pairset(texts):
    norm = lambda s: " ".join(s.lower().split())
    n = len(texts) // 2
    return [tuple(sorted((norm(a), norm(b)))) for a, b in zip(texts[:n], texts[n:])]


def mask(name):
    texts, _ = sim_data(name)
    training = set(pairset(sts("train")[0]))
    val = set(pairset(sts("validation")[0]))
    keep = np.array(
        [pair not in training and pair not in val for pair in pairset(texts)]
    )
    if name == "test":
        for r in json.load(open("audit.json")).values():
            keep[r["sts"]] = False
    return keep


def evaluate(keys):
    raw = {}
    out = {}
    for k in keys:
        out[k] = {}
        raw[k] = {}
        for split in ["test", "sickr", "biosses"]:
            y = np.asarray(sim_data(split)[1])
            keep = mask(split)
            a, b = np.split(vec(k, split, "sts"), 2)
            val = (a * b).sum(1)
            assert np.isfinite(val).all()
            raw[k][split] = val[keep]
            out[k][split] = {
                "n": int(keep.sum()),
                "rho": float(spearmanr(y[keep], val[keep]).statistic),
                "rho_all": float(spearmanr(y, val).statistic),
            }
        for folder in ["data", "nf"]:
            q, d, ids, rel = corpus(folder)
            u, v = [vec(k, folder + suffix, "retrieval") for suffix in ["q", "d"]]
            s = u @ v.T
            assert np.isfinite(s).all() and s.shape == (len(q), len(d))
            r = ranks(s, ids, rel)
            raw[k][folder] = r[:, 0]
            out[k][folder] = {
                "n": len(q),
                "docs": len(d),
                "ndcg10": float(r[:, 0].mean()),
                "recall10": float(r[:, 1].mean()),
            }
        print(k, json.dumps(out[k]), flush=True)
    json.dump(out, open("scores3.json", "w"), indent=2)
    if "google" in keys and "v3" in keys:
        rng = np.random.default_rng(35)
        cis = {}
        for split in ["data", "nf", "test", "sickr", "biosses"]:
            u = raw["v3"][split]
            v = raw["google"][split]
            if split not in ["data", "nf"]:
                y = np.asarray(sim_data(split)[1])[mask(split)]
            vals = []
            for i in range(1000):
                ix = rng.integers(len(u), size=len(u))
                if split in ["data", "nf"]:
                    vals.append((u[ix] - v[ix]).mean())
                else:
                    vals.append(
                        spearmanr(u[ix], y[ix]).statistic
                        - spearmanr(v[ix], y[ix]).statistic
                    )
            cis[split] = np.percentile(vals, [2.5, 97.5]).tolist()
        print(cis)
        json.dump(cis, open("ci3.json", "w"), indent=2)


if __name__ == "__main__":
    import sys

    evaluate(sys.argv[1:] or ["edge", "solo", "mx", "e5", "equal", "v3", "google"])
