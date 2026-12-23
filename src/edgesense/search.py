"""In-memory hybrid search for modest collections. Index order matches input order."""

import numpy as np

from .encoder import EdgeText
from .lexical import Lexical, blend


class HybridSearch:
    def __init__(self, texts, titles=None, folder=None, device=None):
        self.texts = [texts] if isinstance(texts, str) else list(texts)
        if isinstance(titles, str):
            titles = [titles]
        if not self.texts:
            raise ValueError("Supply at least one document")
        self.titles = [""] * len(self.texts) if titles is None else list(titles)
        if len(self.titles) != len(self.texts):
            raise ValueError("Expected one title per document")
        self.encoder = EdgeText(folder=folder, device=device, equal=True)
        # Selected on Natural Questions. See benchmarks/v3/adapt3.json.
        self.weight = 0.05
        self.lex = Lexical(list(zip(self.titles, self.texts)))
        self.docs = self.encoder.documents(self.texts, self.titles)

    def search(self, query, k=10):
        if (
            not isinstance(query, str)
            or not query.strip()
            or not isinstance(k, int)
            or k < 1
        ):
            raise ValueError(
                "Expected a nonempty query string and a positive integer k"
            )
        scores = self.docs @ self.encoder.query(query)[0]
        values = blend(scores, self.lex.score(query), self.weight)
        order = np.argsort(-values)[:k]
        return [
            dict(
                index=int(i),
                title=self.titles[i],
                text=self.texts[i],
                score=float(values[i]),
            )
            for i in order
        ]


if __name__ == "__main__":
    index = HybridSearch(
        [
            "Acceleration is the rate of change of velocity.",
            "Planets travel in elliptical orbits, with the Sun at one focus.",
            "Chemical reactions change the substances present.",
        ],
        ["Motion", "Kepler's first law", "Chemistry"],
    )
    result = index.search("What shape is a planetary orbit?", k=1)
    print(result)
    assert result[0]["index"] == 1
