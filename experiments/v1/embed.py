"""Portable CPU inference. Put this file next to edge.onnx and tokenizer.json."""

from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class EdgeText:
    def __init__(self, folder=None, dim=192, limit=64):
        if dim not in (64, 128, 192):
            raise ValueError("Use 64, 128 or 192 dimensions.")
        if limit is not None and limit < 1:
            raise ValueError("Invalid token limit.")
        folder = Path(folder or Path(__file__).resolve().parent)
        self.dim = dim
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if limit is not None:
            self.tokenizer.enable_truncation(max_length=limit)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(folder / "edge.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts, batch=128):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        out = []
        for i in range(0, len(texts), batch):
            tokens = self.tokenizer.encode_batch(texts[i : i + batch])
            ids = np.array([x.ids for x in tokens], dtype=np.int64)
            if not ids.shape[1] or (ids == 0).all(axis=1).any():
                raise ValueError("Empty text or padding-only input")
            x = self.model.run(["embedding"], {"input_ids": ids})[0][:, : self.dim]
            out.append(x / np.linalg.norm(x, axis=1, keepdims=True).clip(1.0e-8))
        return np.vstack(out)


if __name__ == "__main__":
    encoder = EdgeText()
    docs = [
        "A physician treats patients in the hospital.",
        "The train departs from the station.",
        "A kitten sleeps on a sofa.",
    ]
    q = "Where does a doctor work?"
    scores = encoder.encode(docs) @ encoder.encode(q)[0]
    for i in np.argsort(-scores):
        print(f"{scores[i]:.3f}  {docs[i]}")
