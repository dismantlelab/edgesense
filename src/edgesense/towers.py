from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def prompt(key, task, s):
    if task == "d":
        title, body = s
        if key == "google":
            return "title: " + (title.strip() or "none") + " | text: " + body
        s = (title + " " + body).strip()
    if key == "google":
        return (
            "task: search result | query: "
            if task == "q"
            else "task: sentence similarity | query: "
        ) + s
    if key == "mx" and task == "q":
        return "Represent this sentence for searching relevant passages: " + s
    if key == "e5":
        return ("passage: " if task == "d" else "query: ") + s
    return s


class Tower:
    def __init__(self, key, root=".", device="cuda"):
        self.name = key
        self.device = device
        if key == "google":
            from google_text import model, tok

            self.net = model
            self.t = tok
        elif key == "edge":
            from tokenizers import Tokenizer

            from .weights import load_backbone

            self.t = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
            w = load_backbone(Path(root))
            self.x = w["content.weight"].to(device)
            self.g = w["gate.weight"].to(device)
            self.t.enable_padding()
            return
        else:
            from transformers import AutoModel, AutoTokenizer

            p = str(Path(root) / key)
            if not (Path(p) / "model.safetensors").is_file():
                raise FileNotFoundError(
                    f"Missing {p}/model.safetensors. Run python -m edgesense.download first."
                )
            self.t = AutoTokenizer.from_pretrained(p, local_files_only=True)
            self.net = (
                AutoModel.from_pretrained(p, local_files_only=True, dtype=torch.float32)
                .to(device)
                .eval()
            )

    @torch.inference_mode()
    def encode(self, texts, task, limit=512):
        strings = [prompt(self.name, task, s) for s in texts]
        if self.name == "edge":
            self.t.enable_truncation(max_length=limit)
            output = []
            for i in range(0, len(strings), 128):
                ids = torch.tensor(
                    [e.ids for e in self.t.encode_batch(strings[i : i + 128])],
                    device=self.device,
                )
                a, b = self.g[ids].chunk(2, dim=-1)
                x = self.x[ids] * (
                    1 + F.pad(a[:, 1:], (0, 0, 0, 1)) + F.pad(b[:, :-1], (0, 0, 1, 0))
                )
                output.append(F.normalize(x.sum(1)).cpu())
            return torch.cat(output).numpy()
        tokens = self.t(
            strings,
            truncation=True,
            max_length=limit,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]), reverse=True)
        out = []
        start = 0
        with torch.autocast("cuda", enabled=self.device == "cuda", dtype=torch.float16):
            while start < len(order):
                l = len(tokens[order[start]])
                count = min(128, max(1, 6500 // l))
                ix = order[start : start + count]
                start += len(ix)
                ids = torch.tensor(
                    [
                        tokens[j] + [self.t.pad_token_id] * (l - len(tokens[j]))
                        for j in ix
                    ],
                    device=self.device,
                )
                mask = (
                    torch.arange(l, device=self.device)[None, :]
                    < torch.tensor([len(tokens[j]) for j in ix], device=self.device)[
                        :, None
                    ]
                ).long()

                def forward():
                    z = self.net(
                        input_ids=ids, attention_mask=mask
                    ).last_hidden_state.float()
                    return (
                        z[:, 0]
                        if self.name == "mx"
                        else (z * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
                    )

                pooled = forward()
                if not torch.isfinite(pooled).all():
                    with torch.autocast("cuda", enabled=False):
                        pooled = forward()
                assert torch.isfinite(pooled).all()
                out.append(F.normalize(pooled).cpu())
        return torch.cat(out)[np.argsort(order)].numpy()
