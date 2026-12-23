"""Build optional physically smaller ONNX tables from edge/edge.onnx."""

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from pathlib import Path


def compact(folder="edge"):
    folder = Path(folder)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1

    def session(p):
        return ort.InferenceSession(
            str(p), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    ids = np.random.default_rng(1).integers(1, 24576, size=(128, 64), dtype=np.int64)
    ids[:, 48:] = 0
    path = folder / "edge.onnx"
    full = session(path).run(None, {"input_ids": ids})[0]
    for n in (128, 64):
        m = onnx.load(path)
        for w in m.graph.initializer:
            if w.name == "weights":
                w.CopyFrom(
                    numpy_helper.from_array(
                        numpy_helper.to_array(w)[:, :n].copy(), "weights"
                    )
                )
        m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = n
        onnx.checker.check_model(m)
        out = folder / f"edge{n}.onnx"
        onnx.save(m, out)
        a = session(out).run(None, {"input_ids": ids})[0]
        b = full[:, :n] / np.linalg.norm(full[:, :n], axis=1, keepdims=True)
        np.testing.assert_allclose(a, b, atol=1e-6)
        print(out, out.stat().st_size, "max error", np.abs(a - b).max())


if __name__ == "__main__":
    compact()
