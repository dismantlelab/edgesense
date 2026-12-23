import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d)
        )

    def forward(self, x, mask):
        b, l, d = x.size()
        q, k, v = (
            self.qkv(self.norm(x)).view(b, l, 3, 3, 64).permute(2, 0, 3, 1, 4).unbind(0)
        )
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.proj(z.transpose(1, 2).reshape(b, l, d))
        return x + self.ff(x)


class Encoder(nn.Module):
    def __init__(self, depth=2, d=192, vocab=24576):
        super().__init__()
        self.depth = depth
        self.word = nn.Embedding(vocab, d, padding_idx=0)
        nn.init.normal_(self.word.weight, std=0.05)
        if depth:
            self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.002)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.head.weight)
        for layer in self.blocks:
            nn.init.normal_(layer.proj.weight, std=0.002)
            nn.init.normal_(layer.ff[-1].weight, std=0.002)
            nn.init.zeros_(layer.ff[-1].bias)

    def forward(self, ids):
        mask = ids.ne(0)
        x = self.word(ids)
        if self.depth:
            x = x + self.pos[:, : ids.size(1)]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x) * mask[:, :, None]
        pooled = x.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(self.head(pooled).float(), dim=-1, eps=1e-8)
