"""128-d encoder with neighbor-dependent, directional token weights."""

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from encoder import Encoder


def v1_table():
    base = Encoder(depth=0)
    base.load_state_dict(load_file("qa.safetensors"))
    with torch.no_grad():
        rows = base.head(base.norm(base.word.weight))
        rows[0].zero_()
        return rows


class LocalEncoder(nn.Module):
    def __init__(self, groups=8):
        super().__init__()
        self.groups = groups
        self.content = nn.Embedding(24576, 128, padding_idx=0)
        self.gate = nn.Embedding(24576, groups * 2, padding_idx=0) if groups else None
        if groups:
            nn.init.zeros_(self.gate.weight)

    def initialize(self, rows):
        with torch.no_grad():
            z = rows[:, :128]
            self.content.weight.copy_(z / z.std())
        return self

    def forward(self, ids):
        x = self.content(ids)
        if self.groups:
            # Each token modifies the importance of its immediate neighbors.
            left, right = self.gate(ids).chunk(2, dim=-1)
            prev = F.pad(right[:, :-1], (0, 0, 1, 0))
            nxt = F.pad(left[:, 1:], (0, 0, 0, 1))
            x = x.view(ids.size(0), ids.size(1), self.groups, 128 // self.groups)
            x = (x * (1 + prev + nxt).unsqueeze(-1)).flatten(2)
        return F.normalize(x.sum(1), dim=1)


def load_model(path):
    st = load_file(path)
    g = st["gate.weight"].size(1) // 2 if "gate.weight" in st else 0
    m = LocalEncoder(g)
    m.load_state_dict(st)
    return m.eval()
