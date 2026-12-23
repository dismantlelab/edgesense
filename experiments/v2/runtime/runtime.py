"""Single-query ONNX and native backends with a common tokenizer."""

import ctypes as ct
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


class Text:
    def __init__(self, folder=None, backend="onnx", bits=8, limit=64):
        root = Path(folder or Path(__file__).resolve().parent)
        if bits not in (4, 8) or not 1 <= limit <= 4096:
            raise ValueError("Invalid format or length")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=limit)
        self.tokenizer.no_padding()
        self.backend = backend
        self.bits = bits
        if backend == "onnx":
            if bits != 8:
                raise ValueError("The ONNX graph uses INT8")
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(root / "edge128.onnx"), so, providers=["CPUExecutionProvider"]
            )
        elif backend == "native":
            with np.load(root / f"edge{bits}.npz", allow_pickle=False) as f:
                self.rows = np.ascontiguousarray(f["rows"], dtype=np.uint8)
                self.scales = np.ascontiguousarray(f["scales"], dtype=np.float32)
                self.gate = np.ascontiguousarray(f["gate"], dtype=np.int8)
                self.gain = float(f["gain"].item())
            self.groups = self.gate.shape[1] // 2
            if (
                self.groups not in (1, 8)
                or self.gate.shape != (24576, self.groups * 2)
                or self.rows.shape != (24576, 16 * bits)
                or self.scales.shape != (24576,)
            ):
                raise ValueError("Invalid table shapes")
            self.fn = ct.CDLL(str((root / "libedge.so").resolve())).encode128
            self.fn.argtypes = [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_float,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
            ]
            self.fn.restype = ct.c_int
            self.args = (
                self.rows.ctypes.data,
                self.scales.ctypes.data,
                self.gate.ctypes.data,
                self.gain,
                self.groups,
                bits,
            )
        else:
            raise ValueError("Choose native or onnx")

    def one(self, text):
        ids = self.tokenizer.encode(text).ids
        if not ids or not any(ids):
            raise ValueError("Empty input")
        return self.encode_ids(ids)

    def encode_ids(self, ids):
        x = np.ascontiguousarray(ids, dtype=np.int32).reshape(-1)
        if self.backend == "native":
            out = np.empty(128, np.float32)
            rc = self.fn(x.ctypes.data, x.size, *self.args, out.ctypes.data)
            if rc:
                raise ValueError(f"Invalid input ({rc})")
            return out
        return self.session.run(None, {"input_ids": x[None, :]})[0][0]

    def encode(self, texts):
        if isinstance(texts, str):
            return self.one(texts)[None, :]
        return (
            np.stack([self.one(t) for t in texts])
            if texts
            else np.empty((0, 128), np.float32)
        )


if __name__ == "__main__":
    q = "Where can a patient see a doctor?"
    docs = [
        "A physician works at the hospital.",
        "A pilot lands an aircraft.",
        "I need a glass of water.",
    ]
    m = Text()
    print(docs[(m.encode(docs) @ m.one(q)).argmax()])
