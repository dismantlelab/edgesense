from bench import read
from google_text import model, tok, encode, prompts
import torch, numpy as np, time, json
from torch.nn.functional import normalize
from pathlib import Path

torch.set_num_threads(1)


def measure(fn, count, warm):
    times = []
    for i in range(count + warm):
        t = time.perf_counter_ns()
        x = fn(i)
        elapsed = (time.perf_counter_ns() - t) * 1e-6
        if i >= warm:
            times.append(elapsed)
    return np.percentile(times, [50, 95]).tolist()


_, _, q, d, _, _ = read()


@torch.inference_mode()
def run():
    model.cpu()

    def text(i):
        x = tok(
            prompts["q"] + q[(i - 10) % len(q)],
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        return forward(x.input_ids, x.attention_mask)

    def forward(ids, mask):
        z = model(input_ids=ids, attention_mask=mask).last_hidden_state
        return normalize((z * mask.unsqueeze(-1)).sum(1))

    x = tok(
        prompts["d"] + d[0],
        truncation=True,
        max_length=64,
        padding="max_length",
        return_tensors="pt",
    )
    res = {
        "queries_ms": measure(text, 100, 10),
        "fixed64_ms": measure(
            lambda i: forward(x.input_ids, x.attention_mask), 100, 10
        ),
    }
    print(res)
    json.dump(res, open("google_time.json", "w"))
    model.cuda()
    for k, f in [("q", "queries"), ("d", "corpus")]:
        data = [json.loads(s) for s in open("nf/" + f + ".jsonl")]
        if k == "q":
            keys = set(s.split("\t")[0] for s in open("nf/test.tsv"))
            data = [x for x in data if str(x["_id"]) in keys]
        a = encode(
            [
                ((x.get("title") or "") + " " + x["text"]).strip()
                if k == "d"
                else x["text"]
                for x in data
            ],
            k,
        )
        np.save("nf/gt" + k + ".npy", a)


run()
