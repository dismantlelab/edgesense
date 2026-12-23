"""Fold learned rows into INT8 ONNX and compact INT8/INT4 native lookup tables."""

import os, sys, shutil
from pathlib import Path
import torch, numpy as np
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as T
from model import load_model
from tokenizers import Tokenizer


def tables(m, bits):
    x = m.content.weight.detach().numpy()
    g = (
        m.gate.weight.detach().numpy()
        if m.groups
        else np.zeros((len(x), 2), np.float32)
    )
    assert (
        np.isfinite(x).all()
        and np.isfinite(g).all()
        and not np.any(x[0])
        and not np.any(g[0])
    )
    high = (1 << (bits - 1)) - 1
    scales = np.maximum(np.max(abs(x), axis=1) / high, 1.0e-10).astype(np.float32)
    q = np.rint(x / scales[:, None]).clip(-high, high).astype(np.int8)
    if bits == 4:
        p = (q + 7).astype(np.uint8).reshape(len(q), 8, 16)
        rows = (p[:, :, :8] | (p[:, :, 8:] << 4)).reshape(len(q), 64)
    else:
        rows = q.view(np.uint8)
    gain = np.float32(max(1e-9, np.max(abs(g)) / 127))
    gate = np.rint(g / gain).clip(-127, 127).astype(np.int8)
    return dict(rows=rows, scales=scales, gate=gate, gain=gain)


def graph(t, path):
    g = t["gate"].shape[1] // 2
    const = {
        "table": t["rows"].view(np.int8),
        "scale": t["scales"][:, None],
        "gates": t["gate"],
        "gain": np.asarray(t["gain"], dtype=np.float32),
        "one": np.array(1, np.float32),
        "tiny": np.array(1e-10, np.float32),
        "zero": np.array(0, np.int32),
    }
    for k, v in dict(
        pad=[0, 1, 0, 1],
        first=[0],
        second=[2],
        neg=[-2],
        last=[2**62],
        axis=[1],
        ax3=[3],
        shape=[0, 0, g, 128 // g],
        flat=[0, 128],
        width=[g, g],
    ).items():
        const[k] = np.array(v, np.int64)
    nodes = []

    def add(op, args, name, **kw):
        nodes.append(H.make_node(op, args.split(), name.split(), **kw))

    add("Gather", "table input_ids", "q")
    add("Cast", "q", "f", to=T.FLOAT)
    add("Gather", "scale input_ids", "s")
    add("Pad", "input_ids pad zero", "wide")
    add("Slice", "wide first neg axis", "prev")
    add("Slice", "wide second last axis", "next")
    # Left and right halves are separate constants to avoid materializing unused gates.
    l, r = np.split(const.pop("gates"), 2, axis=1)
    const.update(left=l, right=r)
    add("Gather", "right prev", "p")
    add("Gather", "left next", "n")
    add("Cast", "p", "pf", to=T.FLOAT)
    add("Cast", "n", "nf", to=T.FLOAT)
    add("Add", "pf nf", "ctx")
    add("Mul", "ctx gain", "delta")
    add("Add", "delta one", "weights")
    add("Mul", "weights s", "coeff")
    add("Unsqueeze", "coeff ax3", "alpha")
    add("Reshape", "f shape", "blocks")
    add("Mul", "blocks alpha", "adjusted")
    add("ReduceSum", "adjusted axis", "pooled", keepdims=0)
    add("Reshape", "pooled flat", "vec")
    add("ReduceL2", "vec", "len", axes=[1], keepdims=1)
    add("Max", "len tiny", "norm")
    add("Div", "vec norm", "embedding")
    const.pop("width")
    graph = H.make_graph(
        nodes,
        "EdgeTextV2",
        [H.make_tensor_value_info("input_ids", T.INT32, ["batch", "length"])],
        [H.make_tensor_value_info("embedding", T.FLOAT, ["batch", 128])],
        [N.from_array(a, k) for k, a in const.items()],
    )
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def convert(checkpoint, folder="release"):
    root = Path(folder)
    root.mkdir(exist_ok=True)
    m = load_model(checkpoint)
    for bits in [4, 8]:
        t = tables(m, bits)
        np.savez(root / f"edge{bits}.npz", **t)
    graph(t, root / "edge128.onnx")
    Tokenizer.from_file("tokenizer.json").save(
        str(root / "tokenizer.json"), pretty=False
    )
    for f in ["runtime.py", "edge_kernel.cpp"]:
        shutil.copy(f, root / f)


if __name__ == "__main__":
    convert(sys.argv[1])
