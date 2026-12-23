"""Compare equal-budget pooling and context candidates on the same mini-batches."""

import time, random, math, json, sys
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from safetensors.torch import save_file
from model import LocalEncoder, v1_table
from dev import Dev, roles, tokenize

torch.set_num_threads(1)
B = 384


def sets():
    src = Path("../edge_text_v1")
    names = [
        "all-nli",
        "quora-duplicates",
        "stackexchange-duplicates",
        "agnews",
        "natural-questions",
        "gooaq",
        "simple-wiki",
    ]
    data = {
        s: torch.from_numpy(np.load(src / (s + ".npy")).astype(np.int32)).cuda()
        for s in names
    }
    if Path("hard.npy").is_file():
        data["hard"] = torch.from_numpy(np.load("hard.npy").astype(np.int32)).cuda()
        names += ["hard"] * 4
    else:
        names += ["natural-questions", "gooaq"]
    print("sources", {k: len(v) for k, v in data.items()})
    return data, names


def fit(g, rows, data, names, dev, examples, steps):
    # The same initial content vectors, data schedule and device RNG for each candidate.
    m = LocalEncoder(g).initialize(rows).cuda()
    torch.manual_seed(301)
    rng = random.Random(301)
    params = [{"params": m.content.parameters()}]
    if g:
        params.append({"params": m.gate.parameters()})
    opt = torch.optim.AdamW(params, weight_decay=0.015, betas=(0.9, 0.98), fused=True)
    labels = torch.arange(B, device="cuda")
    best = -999
    stats = []
    start = time.monotonic()
    for i in range(steps + 1):
        if i % 400 == 0 or i == steps:
            r = dev.test(m)
            score = 0.55 * r["rho"] + 0.45 * r["mrr"]
            if i and score > best:
                best = score
                save_file(
                    m.state_dict(), "group%d.safetensors" % g, metadata={"step": str(i)}
                )
            rec = dict(
                groups=g,
                step=i,
                score=score,
                loss=float(torch.stack(stats).mean()) if stats else None,
                seconds=time.monotonic() - start,
                **r,
            )
            stats = []
            print(json.dumps(rec), flush=True)
            with open("fit.jsonl", "a") as f:
                print(json.dumps(rec), file=f)
        if i == steps:
            break
        rate = min(1.0, (i + 1) / 120) * (
            0.1 + 0.9 * math.cos(i / steps * math.pi / 2) ** 2
        )
        for group, lr in zip(opt.param_groups, [0.003, 0.009]):
            group["lr"] = lr * rate
        key = rng.choice(names)
        src = data[key]
        n = (
            32
            if key in ("all-nli", "quora-duplicates", "stackexchange-duplicates")
            else 64
        )
        batch = (
            src[torch.randint(len(src), (B,), device="cuda"), :, :n]
            .transpose(0, 1)
            .reshape(-1, n)
        )
        batch = batch.masked_fill(torch.rand(batch.shape, device="cuda") < 0.015, 0)
        vectors = m(batch)
        q, d = vectors[:B], vectors[B:]
        loss = 0.0
        # Query-to-document loss includes all provided hard negatives.
        # Use only positive documents in the reverse direction.
        for width, w in [(128, 0.85), (64, 0.15)]:
            a, b = (F.normalize(x[:, :width]) for x in (q, d))
            sim = (a @ b.T) / 0.045
            loss += w * (
                0.65 * F.cross_entropy(sim, labels)
                + 0.35 * F.cross_entropy(sim[:, :B].T, labels)
            )
        if i % 4 == 0:
            tri = examples[torch.randint(len(examples), (96,), device="cuda")]
            a, p, h = m(tri.reshape(-1, 20)).reshape(-1, 3, 128).unbind(1)
            loss = loss + 0.15 * F.softplus((0.035 - (a * (p - h)).sum(1)) * 25).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        stats.append(loss.detach())
    print("peak allocated MB", torch.cuda.max_memory_allocated() / 1e6)


if __name__ == "__main__":
    rows = v1_table()
    data, names = sets()
    dev = Dev()
    examples = tokenize([s for r in roles(True, 4096) for s in r], 20).reshape(
        -1, 3, 20
    )
    for g in [0, 1, 8]:
        fit(
            g,
            rows,
            data,
            names,
            dev,
            examples,
            int(sys.argv[1]) if len(sys.argv) > 1 else 2400,
        )
