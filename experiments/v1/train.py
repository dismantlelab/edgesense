import sys, os, math, time, json, random
import torch, numpy as np, pyarrow.parquet as pq
from torch.nn import functional as F
from tokenizers import Tokenizer
from scipy.stats import spearmanr
from safetensors.torch import save_file, load_file
from encoder import Encoder

torch.set_num_threads(1)
B = 384


def validation():
    data = pq.read_table("data/stsvalidation").to_pydict()
    tok = Tokenizer.from_file("tokenizer.json")
    tok.enable_padding(length=48)
    tok.enable_truncation(max_length=48)
    ids = torch.tensor(
        [e.ids for e in tok.encode_batch(data["sentence1"] + data["sentence2"])],
        device="cuda",
    )
    return ids, data["score"]


@torch.no_grad()
def validate(model, val):
    ids, y = val
    model.eval()
    a, b = torch.cat([model(x) for x in ids.split(B)]).chunk(2)
    model.train()
    return [
        round(
            float(
                spearmanr(
                    F.cosine_similarity(a[:, :d], b[:, :d]).cpu().numpy(), y
                ).statistic
            ),
            5,
        )
        for d in [192, 128, 64]
    ]


def train(depth, steps, name, sources, init=None):
    torch.manual_seed(121)
    rng = random.Random(121)
    model = Encoder(depth).cuda()
    if init:
        model.load_state_dict(load_file(init))
    data = [
        torch.from_numpy(np.load(s + ".npy").astype(np.int32)).cuda() for s in sources
    ]
    val = validation()
    print(
        name,
        sum(p.numel() for p in model.parameters()),
        [len(x) for x in data],
        flush=True,
    )
    optim = torch.optim.AdamW(
        [
            {"params": model.word.parameters()},
            {"params": [p for k, p in model.named_parameters() if k != "word.weight"]},
        ],
        betas=(0.9, 0.98),
        weight_decay=0.02,
        fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    labels = torch.arange(B, device="cuda")
    best = -1
    losses = []
    start = time.monotonic()
    for i in range(steps + 1):
        if i % 250 == 0 or i == steps:
            scores = validate(model, val)
            rec = dict(
                run=name,
                step=i,
                seconds=round(time.monotonic() - start, 1),
                loss=round(float(torch.stack(losses).mean()), 4) if losses else None,
                sts_dev=scores,
                peak_mb=round(torch.cuda.max_memory_allocated() / 1e6),
            )
            print(json.dumps(rec), flush=True)
            with open(name + ".jsonl", "a") as f:
                print(json.dumps(rec), file=f)
            if scores[0] > best:
                best = scores[0]
                save_file(
                    model.state_dict(),
                    name + ".tmp",
                    metadata={"depth": str(depth), "step": str(i)},
                )
                os.replace(name + ".tmp", name + ".safetensors")
            losses = []
        if i == steps:
            break
        rate = min(1, (i + 1) / min(200, steps * 0.1)) * (
            0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * i / steps))
        )
        for group, lr in zip(
            optim.param_groups, ([0.0012, 0.00025] if init else [0.003, 0.00045])
        ):
            group["lr"] = lr * rate
        j = rng.randrange(len(data))
        src = data[j]
        length = (
            32
            if sources[j] in ("quora-duplicates", "all-nli", "stackexchange-duplicates")
            else 64
        )
        ids = (
            src[torch.randint(len(src), (B,), device="cuda"), :, :length]
            .transpose(0, 1)
            .reshape(B * 2, length)
        )
        ids = ids.masked_fill(torch.rand(ids.shape, device="cuda") < 0.025, 0)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            a, b = model(ids).chunk(2)
            loss = 0
            for d, w in [(192, 0.6), (128, 0.25), (64, 0.15)]:
                logits = (F.normalize(a[:, :d]) @ F.normalize(b[:, :d]).T) / 0.055
                loss = (
                    loss
                    + w
                    * (
                        F.cross_entropy(logits, labels)
                        + F.cross_entropy(logits.T, labels)
                    )
                    * 0.5
                )
        losses.append(loss.detach())
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        sets = ["all-nli", "quora-duplicates", "stackexchange-duplicates"]
        for s in sets:
            while not os.path.exists(s + ".npy"):
                time.sleep(2)
        for depth in (0, 2):
            train(depth, 750, "pilot" + str(depth), sets)
    else:
        depth, steps, name, sets, *init = sys.argv[1:]
        train(int(depth), int(steps), name, sets.split(","), *init)
