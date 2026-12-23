import torch
from torch.nn import functional as F

from edgesense.heads import Solo

if __name__ == "__main__":
    import json

    import numpy as np
    from safetensors.torch import save_file
    from train import score, targets

    def read(name):
        return torch.from_numpy(np.load("cache/edge_" + name + ".npy")).cuda()

    torch.manual_seed(17)
    for task in ["sts", "retrieval"]:
        if task == "sts":
            a, b = read("train").chunk(2)
            da, db = read("validation").chunk(2)
            y, dy = targets("train"), targets("validation")
        else:
            a = read("marcoq")
            b, h = read("marcod").chunk(2)
            da, db = read("devq"), read("devd")
            dy = None
        net = Solo().cuda()
        optim = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.1)
        best = -1.0
        for step in range(301):
            if step % 20 == 0:
                s = score(net, da, db, dy)
                if s > best:
                    best = s
                    save_file(net.state_dict(), "solo_" + task + ".safetensors")
                    json.dump(
                        {"step": step, "dev": best}, open("solo_" + task + ".json", "w")
                    )
                print(task, step, s, flush=True)
            if step == 300:
                break
            idx = torch.randint(len(a), (192,), device="cuda")
            x, z = net(a[idx]), net(b[idx])
            if task == "sts":
                pred = (x * z).sum(1)
                target = y[idx]
                loss = (
                    1
                    - F.cosine_similarity(
                        (pred - pred.mean())[None], (target - target.mean())[None]
                    ).mean()
                )
            else:
                neg = net(h[idx])
                sim = x @ torch.cat([z, neg]).T
                loss = F.cross_entropy(sim / 0.045, torch.arange(len(x), device="cuda"))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
