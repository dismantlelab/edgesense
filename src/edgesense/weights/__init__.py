"""Read the original checkpoint directly from its byte parts."""

import hashlib
from pathlib import Path

BACKBONE_SHA256 = "a79e4147139e656501b3fd5e5bfd7e6f28f3eb91bcaa7a6b62713441b25a3b90"


def join_parts(target, expected):
    parts = sorted(target.parent.glob(target.name + ".part??"))
    data = b"".join(p.read_bytes() for p in parts)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Missing or damaged checkpoint parts for {target}")
    return data


def load_backbone(folder):
    from safetensors.torch import load, load_file

    target = Path(folder) / "selected.safetensors"
    if target.is_file():
        return load_file(target)
    return load(join_parts(target, BACKBONE_SHA256))
