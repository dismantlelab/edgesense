import requests, pathlib, concurrent.futures as cf
import pyarrow.parquet as pq

d = pathlib.Path("data")
d.mkdir(exist_ok=True)
base = "https://huggingface.co/datasets/sentence-transformers/"
files = {
    k: base + k + "/resolve/main/" + sub + "/train-00000-of-00001.parquet"
    for k, sub in [
        ("all-nli", "pair"),
        ("quora-duplicates", "pair"),
        ("stackexchange-duplicates", "title-title-pair"),
        ("agnews", "pair"),
        ("simple-wiki", "pair"),
        ("natural-questions", "pair"),
    ]
}
files.update(gooaq=base + "gooaq/resolve/main/pair/train-00000-of-00002.parquet")
for split in ["validation", "test"]:
    files["sts" + split] = (
        base + "stsb/resolve/main/data/" + split + "-00000-of-00001.parquet"
    )
for name in ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"]:
    files[name.split("/")[-1]] = (
        "https://huggingface.co/datasets/mteb/scifact/resolve/main/" + name
    )


def download(kv):
    k, url = kv
    f = d / k
    for i in range(3):
        try:
            if not f.exists():
                with requests.get(url, stream=True, timeout=75) as r:
                    if r.status_code != 200:
                        print(k, r.status_code)
                        continue
                    with open(str(f) + ".tmp", "wb") as w:
                        for part in r.iter_content(1048576):
                            w.write(part)
                pathlib.Path(str(f) + ".tmp").rename(f)
            if "." not in k:
                a = pq.ParquetFile(f)
                print(k, f.stat().st_size, a.metadata.num_rows, a.schema.names)
            else:
                print(k, f.stat().st_size)
            return
        except Exception as e:
            print(k, type(e).__name__)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(download, files.items()))
