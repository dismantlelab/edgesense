import torch, numpy as np
from encoder import Encoder
from train import validation, validate
from safetensors.torch import load_file
from tokenizers import Tokenizer
import sys, pyarrow.parquet as pq

torch.set_num_threads(1)
d = pq.read_table("data/natural-questions").slice(95000, 1500)
tok = Tokenizer.from_file("tokenizer.json")
tok.enable_padding(length=64)
tok.enable_truncation(max_length=64)
ids = torch.tensor(
    [e.ids for e in tok.encode_batch(d[0].to_pylist() + d[1].to_pylist())],
    device="cuda",
)
val = validation()
with torch.no_grad():
    for name in sys.argv[1:]:
        st = load_file(name + ".safetensors")
        m = Encoder(2 if "pos" in st else 0).cuda()
        m.load_state_dict(st)
        a, b = torch.cat([m(z) for z in ids.split(256)]).chunk(2)
        s = a @ b.T
        rank = (s > s.diag()[:, None]).sum(1) + 1
        print(
            name,
            "sts",
            validate(m, val),
            "Recall@1/10",
            [(rank <= k).float().mean().item() for k in [1, 10]],
            "MRR",
            (1 / rank).mean().item(),
        )
