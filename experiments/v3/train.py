import json

import numpy as np
import torch
from corpora import sts
from safetensors.torch import save_file
from scipy.stats import spearmanr
from torch.nn import functional as F

from edgesense.heads import Metric

torch.set_num_threads(1)


def feat(name):
    return torch.cat(
        [
            torch.from_numpy(np.load("cache/" + k + "_" + name + ".npy")).cuda()
            for k in ["mx", "e5", "edge"]
        ],
        1,
    )


def targets(split):
    return torch.tensor(sts(split)[1], device="cuda").float()


@torch.no_grad()
def score(model, a, b, y):
    a, b = model(a), model(b)
    if y is not None:
        return float(spearmanr((a * b).sum(1).cpu().numpy(), y.cpu().numpy()).statistic)
    sim = a @ b.T
    rank = 1 + (sim > sim.diagonal()[:, None]).sum(1)
    return float((1.0 / rank).mean())


def train(task):
    if task == "sts":
        a, b = feat("train").chunk(2)
        y = targets("train")
        da, db = feat("validation").chunk(2)
        dy = targets("validation")
    else:
        a = feat("marcoq")
        b, h = feat("marcod").chunk(2)
        da, db = feat("devq"), feat("devd")
        y = dy = None
    best = -1.0
    for center in [0.0, 0.65, 1.0]:
        torch.manual_seed(341)
        net = Metric().cuda()
        net.offset.copy_(center * torch.cat([a, b]).mean(0))
        opt = torch.optim.AdamW(
            [
                {"params": [net.mixture], "lr": 0.035},
                {"params": [net.gain], "lr": 0.012},
                {
                    "params": list(net.up.parameters()) + list(net.down.parameters()),
                    "lr": 0.0005,
                },
            ],
            weight_decay=0.05,
        )
        for step in range(201):
            if step in [0, 5, 15, 30, 50, 75, 100, 150, 200]:
                val = score(net, da, db, dy)
                info = {
                    "task": task,
                    "center": center,
                    "step": step,
                    "dev": val,
                    "weights": net.mixture.softmax(0).detach().cpu().tolist(),
                }
                print(json.dumps(info), flush=True)
                if val > best:
                    best = val
                    save_file(net.state_dict(), task + ".safetensors")
                    json.dump(info, open(task + ".json", "w"), indent=2)
            if step == 200:
                break
            ix = torch.randint(len(a), (192,), device="cuda")

            def apply(t):
                return net(F.dropout(t[ix], 0.035, training=True))

            p, q = apply(a), apply(b)
            if task == "sts":
                s = (p * q).sum(1)
                u = y[ix]
                delta = u[:, None] - u[None, :]
                ranking = F.softplus(-18 * (s[:, None] - s[None, :]))
                ranking = (ranking * (delta > 0.05)).sum() / (
                    delta > 0.05
                ).sum().clamp_min(1)
                sim = F.cosine_similarity(
                    (s - s.mean())[None, :], (u - u.mean())[None, :]
                )
                loss = ranking + 0.6 * (1 - sim.mean())
            else:
                hard = apply(h)
                logits = (p @ torch.cat([q, hard]).T) / 0.035
                labels = torch.arange(len(ix), device="cuda")
                loss = (
                    F.cross_entropy(logits, labels)
                    + 0.4 * F.softplus((p * (hard - q)).sum(1) * 25).mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
    print("best", task, best)


if __name__ == "__main__":
    train("sts")
    train("retrieval")
