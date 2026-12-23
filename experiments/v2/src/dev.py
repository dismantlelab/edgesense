import numpy as np, torch, pyarrow.parquet as pq
from tokenizers import Tokenizer
from scipy.stats import spearmanr


def tokenize(texts, length, device="cuda"):
    t = Tokenizer.from_file("tokenizer.json")
    t.enable_padding(length=length)
    t.enable_truncation(max_length=length)
    return torch.tensor(
        [e.ids for e in t.encode_batch(texts)], device=device, dtype=torch.int32
    )


def roles(training=False, count=384):
    # Paired templates isolate argument order. No benchmark labels are used.
    if training:
        people = "man woman boy girl driver teacher officer soldier doctor child person student pilot actor engineer lawyer nurse baker adult scientist runner captain worker guard manager artist writer author coach farmer director musician mother father son daughter chef employee".split()
        verbs = "called helped saw visited met followed hired asked attacked protected supported praised thanked pushed informed warned blamed chased taught reported rescued invited stopped".split()
    else:
        people = "mechanic gardener singer dancer librarian detective architect professor judge mayor cyclist passenger journalist senator photographer customer hunter".split()
        verbs = "greeted questioned spotted guided contacted surprised filmed recognized noticed phoned interviewed".split()
    rng = np.random.default_rng(544 if training else 1972)
    out = []
    for _ in range(count):
        x, y = rng.choice(people, size=2, replace=False)
        v = rng.choice(verbs)
        if training:
            out.append((f"the {x} {v} the {y}", f"a {x} {v} a {y}", f"a {y} {v} a {x}"))
        else:
            out.append(
                (
                    f"yesterday the {x} {v} the {y}",
                    f"the {x} {v} the {y} today",
                    f"the {y} {v} the {x} today",
                )
            )
    return out


class Dev:
    def __init__(self):
        sts = pq.read_table("data/stsvalidation").to_pydict()
        self.y = sts["score"]
        self.s = tokenize(sts["sentence1"] + sts["sentence2"], 48)
        p = pq.read_table("data/natural-questions").slice(95000, 1500)
        self.p = tokenize(p[0].to_pylist() + p[1].to_pylist(), 64)
        self.role = tokenize([s for triple in roles() for s in triple], 20)

    @torch.no_grad()
    def test(self, m):
        def embed(ids):
            return torch.cat([m(x) for x in ids.split(256)])

        a, b = embed(self.s).chunk(2)
        rho = float(spearmanr((a * b).sum(-1).cpu().numpy(), self.y).statistic)
        q, d = embed(self.p).chunk(2)
        scores = q @ d.T
        ranks = (scores > scores.diag()[:, None]).sum(1) + 1
        q, p, n = embed(self.role).reshape(-1, 3, 128).unbind(1)
        gap = (q * (p - n)).sum(1)
        return dict(
            rho=rho,
            r1=(ranks == 1).float().mean().item(),
            mrr=ranks.float().reciprocal().mean().item(),
            role_margin=float(gap.mean()),
            swap_distance=float((1 - (p * n).sum(1)).mean()),
        )
