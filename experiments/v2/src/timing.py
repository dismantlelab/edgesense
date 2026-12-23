"""Matched PyTorch CPU and CUDA timing for the text towers. Run after training."""

import torch, time, os, json
import numpy as np
from google_text import model, tok, prompts
from model import load_model, v1_table
from bench import read
from torch.nn import functional as F
from tokenizers import Tokenizer

torch.set_num_threads(1)


def time_it(fn, warm, count, cuda):
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    times = []
    for i in range(warm + count):
        sync()
        start = time.perf_counter_ns()
        x = fn(i)
        sync()
        stop = time.perf_counter_ns()
        if i >= warm:
            times.append((stop - start) / 1e6)
    assert torch.isfinite(x).all() and torch.allclose(
        x.float().norm(dim=-1), torch.ones(x.shape[0], device=x.device), atol=0.002
    )
    return dict(
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        iterations=count,
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    _, _, queries, docs, _, _ = read()
    g = tok(
        [prompts["d"] + d for d in docs[:96]],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )
    custom = Tokenizer.from_file("tokenizer.json")
    custom.enable_truncation(max_length=64)
    custom.enable_padding(length=64)
    e = torch.tensor([x.ids for x in custom.encode_batch(docs[:96])])
    old = v1_table()
    new = load_model("selected.safetensors")
    report = {}
    for device, b in [("cpu", 1), ("cuda", 1), ("cuda", 32)]:
        key = device + "_" + str(b)
        model.to(device)
        new.to(device)
        rows = old.to(device)
        data = e.to(device)
        ids = g.input_ids.to(device)
        mask = g.attention_mask.to(device)

        def ref(i):
            k = (i * b) % (96 - b + 1)
            a = mask[k : k + b]
            x = model(input_ids=ids[k : k + b], attention_mask=a).last_hidden_state
            return F.normalize((x.float() * a.unsqueeze(-1)).sum(1))

        def v1(i):
            k = (i * b) % (96 - b + 1)
            return F.normalize(F.embedding(data[k : k + b], rows).sum(1))

        def v2(i):
            k = (i * b) % (96 - b + 1)
            return new(data[k : k + b])

        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            report[key] = {}
            for name, fn in [("google", ref), ("v1_folded", v1), ("v2", v2)]:
                report[key][name] = time_it(
                    fn, 8, 50 if device == "cpu" else 80, device == "cuda"
                )
                print(key, name, report[key][name], flush=True)
    json.dump(report, open("matched.json", "w"), indent=2)


if __name__ == "__main__":
    main()
