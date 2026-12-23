from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
import numpy as np, pyarrow.parquet as pq, random, time, itertools, os, json

os.environ["RAYON_NUM_THREADS"] = "2"
sources = {
    "all-nli": 315000,
    "quora-duplicates": 150000,
    "stackexchange-duplicates": 305000,
    "simple-wiki": 103000,
    "agnews": 350000,
    "natural-questions": 90000,
    "gooaq": 150000,
}


def pairs(src):
    for b in pq.ParquetFile("data/" + src).iter_batches(batch_size=8192):
        for a, c in zip(b[0].to_pylist(), b[1].to_pylist()):
            if a and c and a.strip().lower() != c.strip().lower():
                yield a[:550], c[:550]


if not os.path.exists("tokenizer.json"):
    t = Tokenizer(models.BPE(unk_token="[UNK]", continuing_subword_prefix="##"))
    t.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=True)
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tr = trainers.BpeTrainer(
        vocab_size=24576,
        min_frequency=3,
        show_progress=False,
        special_tokens=["[PAD]", "[UNK]", "[MASK]"],
        continuing_subword_prefix="##",
        limit_alphabet=800,
    )
    t.train_from_iterator(
        (v for src in sources for p in itertools.islice(pairs(src), 18000) for v in p),
        tr,
    )
    t.save("tokenizer.json")
else:
    t = Tokenizer.from_file("tokenizer.json")
print(time.ctime(), t.get_vocab_size())
t.enable_truncation(max_length=64)
t.enable_padding(length=64, pad_id=0, pad_token="[PAD]")
for src, n in sources.items():
    if os.path.exists(src + ".npy"):
        continue
    it = itertools.islice(pairs(src), n)
    out = np.zeros((n, 2, 64), np.uint16)
    i = 0
    while True:
        batch = list(itertools.islice(it, 2048))
        if not batch:
            break
        enc = t.encode_batch_fast([s for p in batch for s in p])
        out[i : i + len(batch)] = np.array([x.ids for x in enc], np.uint16).reshape(
            -1, 2, 64
        )
        i += len(batch)
    keep = (out[:i, :, 1] != 0).all(1) & (out[:i, 0] != out[:i, 1]).any(1)
    np.save(src + ".tmp.npy", out[:i][keep])
    os.replace(src + ".tmp.npy", src + ".npy")
    print(time.ctime(), src, int(keep.sum()), round((out[:i] != 0).sum() / i, 1))
    del out
