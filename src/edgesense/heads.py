"""Task-specific projections operate independently on each text."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = (1024, 1024, 128)
DIM = sum(WIDTHS)


class Metric(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.zeros(DIM))
        self.mixture = nn.Parameter(torch.tensor([0.50, 0.47, 0.03]).log())
        self.gain = nn.Parameter(torch.zeros(DIM))
        self.down = nn.Linear(DIM, 64, bias=False)
        self.up = nn.Linear(64, DIM, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        blocks = (x - self.offset).split(WIDTHS, dim=-1)
        w = self.mixture.softmax(0).sqrt()
        z = torch.cat([F.normalize(b, dim=-1) * w[i] for i, b in enumerate(blocks)], -1)
        z = z * self.gain.clamp(-1, 1).exp()
        return F.normalize(z + self.up(self.down(z)), dim=-1)


class Solo(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128, bias=False)
        )
        nn.init.zeros_(self.proj[-1].weight)
        self.scale = nn.Parameter(torch.zeros(128))

    def forward(self, x):
        return F.normalize(x * self.scale.exp() + self.proj(x * 11.3), dim=1)
