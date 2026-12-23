import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from edgesense.towers import Tower

if __name__ == "__main__":
    from corpora import batches

    torch.set_num_threads(1)
    for key in sys.argv[1:]:
        net = Tower(key)
        for name, task, items in batches(key != "google"):
            path = Path("cache") / f"{key}_{name}.npy"
            if path.is_file():
                continue
            t = time.monotonic()
            res = net.encode(items, task)
            np.save("interim_" + key + ".npy", res)
            os.replace("interim_" + key + ".npy", path)
            print(
                key,
                name,
                res.shape,
                round(time.monotonic() - t, 2),
                time.ctime(),
                flush=True,
            )
        del net
        torch.cuda.empty_cache()
