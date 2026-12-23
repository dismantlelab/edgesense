"""Install pinned public model files. Datasets and the benchmark reference are optional."""

import argparse
import hashlib
import os
from pathlib import Path

import requests

from .paths import model_home

ROOT = model_home()
MODELS = {
    "mx": (
        "mixedbread-ai/mxbai-embed-large-v1",
        "b33106f585b9ce46904ad7443a3b52b7a63e231c",
    ),
    "e5": ("intfloat/e5-large-v2", "f169b11e22de13617baa190a028a32f3493550b6"),
    "ref": ("google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e"),
}
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url, name):
    dest = ROOT / name
    hashes = {
        s.split()[1].replace("../edge_text_v2/", ""): s.split()[0]
        for s in (Path(__file__).parent / "assets.sha256").read_text().splitlines()
    }
    if not dest.exists():
        print("Downloading", name, flush=True)
        dest.parent.mkdir(exist_ok=True, parents=True)
        temp = dest.with_suffix(dest.suffix + ".download")
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with temp.open("wb") as f:
                for part in r.iter_content(1024 * 1024):
                    f.write(part)
        if name in hashes and digest(temp) != hashes[name]:
            raise ValueError("Source changed for " + name)
        os.replace(temp, dest)
    elif name in hashes and digest(dest) != hashes[name]:
        raise ValueError("Unexpected hash for " + name)


def install(evaluation=False):
    for key, (repo, rev) in MODELS.items():
        if key == "ref" and not evaluation:
            continue
        for fn in FILES:
            if key == "ref" and fn in ("vocab.txt", "special_tokens_map.json"):
                continue
            get(f"https://huggingface.co/{repo}/resolve/{rev}/{fn}", key + "/" + fn)
    if not evaluation:
        return
    base = "https://huggingface.co/datasets/"
    for name, repo in [("data", "scifact"), ("nf", "nfcorpus")]:
        for f in ["queries.jsonl", "corpus.jsonl", "qrels/test.tsv"]:
            get(base + "mteb/" + repo + "/resolve/main/" + f, name + "/" + Path(f).name)
    for s in ["train", "validation", "test"]:
        get(
            base
            + "sentence-transformers/stsb/resolve/main/data/"
            + s
            + "-00000-of-00001.parquet",
            ("" if s == "train" else "data/") + "sts" + s,
        )
    get(
        base
        + "sentence-transformers/natural-questions/resolve/main/pair/train-00000-of-00001.parquet",
        "data/natural-questions",
    )
    get(
        base
        + "sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1/resolve/main/triplet-hard/train-00000-of-00017.parquet",
        "triples.parquet",
    )
    for key, rev in [
        ("sickr", "b93b4e08b707e9c9bc478e543495c3ced0b9d81e"),
        ("biosses", "f4f1265a7a4b0c99e6da09859b887bdb1f36d8ed"),
    ]:
        get(
            base + "mteb/" + key + "-sts/resolve/" + rev + "/test.jsonl.gz",
            key + ".jsonl.gz",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluation", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    ROOT = args.root.resolve()
    install(args.evaluation)
    print("Ready")
