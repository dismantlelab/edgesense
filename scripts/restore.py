"""Assemble the optional full checkpoints for historical scripts and export."""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/edgesense"))
from weights import BACKBONE_SHA256, join_parts

V1_SHA256 = "6d7393d6a3b0cd8a34da1a45390b2d786bf95c8c3b0971a5f79a11ac3c0f2f27"


def restore(output, expected):
    if output.exists():
        if hashlib.sha256(output.read_bytes()).hexdigest() != expected:
            raise FileExistsError(
                f"Refusing to overwrite a different checkpoint at {output}"
            )
    else:
        data = join_parts(output, expected)
        with output.open("xb") as f:
            f.write(data)
    print("Verified", output.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--v1-only", action="store_true")
    mode.add_argument("--v2-only", action="store_true")
    args = parser.parse_args()
    if not args.v2_only:
        restore(ROOT / "experiments/v1/weights/qa.safetensors", V1_SHA256)
    if not args.v1_only:
        restore(ROOT / "src/edgesense/weights/selected.safetensors", BACKBONE_SHA256)
