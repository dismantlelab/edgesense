"""Fold the trained model into a single INT8 table. Run with one argument, the training run name."""

from pathlib import Path
import sys, json
import torch, numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper
from encoder import Encoder
from safetensors.torch import load_file


def export(name, output="edge"):
    torch.set_num_threads(1)
    p = Path(output)
    p.mkdir(exist_ok=True)
    m = Encoder(depth=0)
    m.load_state_dict(load_file(name + ".safetensors"))
    m.eval()
    with torch.no_grad():
        rows = m.head(m.norm(m.word.weight)).numpy()
        rows[0] = 0.0
    scale = np.maximum(np.abs(rows).max(1, keepdims=True) / 127.0, 1.0e-9)
    table = np.rint(rows / scale).clip(-127, 127).astype(np.int8)
    arrays = {
        "weights": table,
        "scales": scale,
        "axis": np.array([1], np.int64),
        "epsilon": np.array([1.0e-8], np.float32),
    }
    nodes = [
        h.make_node("Gather", ["weights", "input_ids"], ["rows"], axis=0),
        h.make_node("Gather", ["scales", "input_ids"], ["scale"], axis=0),
        h.make_node("Cast", ["rows"], ["unscaled"], to=T.FLOAT),
        h.make_node("Mul", ["unscaled", "scale"], ["tokens"]),
        h.make_node("ReduceSum", ["tokens", "axis"], ["pooled"], keepdims=0),
        h.make_node("ReduceL2", ["pooled"], ["norm"], axes=[1], keepdims=1),
        h.make_node("Max", ["norm", "epsilon"], ["denom"]),
        h.make_node("Div", ["pooled", "denom"], ["embedding"]),
    ]
    graph = h.make_graph(
        nodes,
        "EdgeText192",
        [h.make_tensor_value_info("input_ids", T.INT64, ["batch", "tokens"])],
        [h.make_tensor_value_info("embedding", T.FLOAT, ["batch", 192])],
        initializer=[numpy_helper.from_array(v, k) for k, v in arrays.items()],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, p / "edge.onnx")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("tokenizer.json")
    tok.save(str(p / "tokenizer.json"), pretty=False)
    print(
        "exported",
        name,
        (p / "edge.onnx").stat().st_size,
        (p / "tokenizer.json").stat().st_size,
    )


if __name__ == "__main__":
    export(*sys.argv[1:])
