import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from edgesense.towers import Tower


def extra(name):
    data = list(map(json.loads, gzip.open(name + ".jsonl.gz", "rt")))
    return [x["sentence1"] for x in data] + [x["sentence2"] for x in data], [
        x["score"] for x in data
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    for key in sys.argv[1:]:
        tower = Tower(key)
        for name in ["sickr", "biosses"]:
            path = Path("cache") / f"{key}_{name}.npy"
            if path.is_file():
                continue
            x = extra(name)[0]
            res = tower.encode(x, "sts")
            print(key, name, res.shape, flush=True)
            np.save("extra_tmp.npy", res)
            os.replace("extra_tmp.npy", path)
        del tower
        torch.cuda.empty_cache()
