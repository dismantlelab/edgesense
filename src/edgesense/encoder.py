"""EdgeText v3 inference. All inputs and outputs stay on the local machine."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .heads import Metric, Solo
from .paths import WEIGHTS, model_home
from .towers import Tower


class EdgeText:
    """Return normalized 2D embedding arrays. Use query and documents together.

    Set independent=True for the offline EdgeText variant, or equal=True
    for a concatenation of the two pretrained encoders. A custom folder
    must contain all assets needed by the chosen mode.
    """

    def __init__(self, folder=None, device=None, independent=False, equal=False):
        self.root = Path(folder) if folder is not None else WEIGHTS
        external = self.root if folder is not None else model_home()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if equal and independent:
            raise ValueError("Select only one comparison mode")
        self.equal = equal
        if equal:
            self.towers = [Tower(k, external, self.device) for k in ("mx", "e5")]
            self.width = 2048
            return
        self.towers = [
            Tower(k, self.root if k == "edge" else external, self.device)
            for k in (["edge"] if independent else ["mx", "e5", "edge"])
        ]
        self.heads = {}
        for task in ["sts", "retrieval"]:
            head = Solo() if independent else Metric()
            name = ("solo_" if independent else "") + task + ".safetensors"
            head.load_state_dict(load_file(self.root / name))
            self.heads[task] = head.to(self.device).eval()
        self.width = 128 if independent else 2176

    @torch.inference_mode()
    def _batch(self, texts, task):
        if not texts:
            return np.empty((0, self.width), dtype=np.float32)
        x = np.concatenate([m.encode(texts, task) for m in self.towers], axis=1)
        if self.equal:
            return x / np.float32(np.sqrt(2.0))
        v = self.heads["sts" if task == "sts" else "retrieval"](
            torch.from_numpy(x).to(self.device)
        )
        if not torch.isfinite(v).all():
            raise ValueError("Non-finite output")
        return v.cpu().numpy()

    def encode(self, texts, task="sts", titles=None):
        if task not in ["sts", "q", "d"]:
            raise ValueError("Use sts, q or d")
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Expected nonempty strings")
        if task == "d":
            if titles is None:
                titles = [""] * len(texts)
            if isinstance(titles, str):
                titles = [titles]
            if len(titles) != len(texts):
                raise ValueError("Supply exactly one title per document")
            texts = list(zip(titles, texts))
        elif titles is not None:
            raise ValueError("Titles require documents")
        if not texts:
            return self._batch([], task)
        return np.concatenate(
            [self._batch(texts[i : i + 512], task) for i in range(0, len(texts), 512)]
        )

    def query(self, texts):
        return self.encode(texts, "q")

    def documents(self, texts, titles=None):
        return self.encode(texts, "d", titles)
