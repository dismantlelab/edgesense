"""Opt-in token cache for repeated English vocabulary in local search."""

import functools, re
from runtime import Text

_parts = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]")
_bad = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|\[")


class CachedText(Text):
    def __init__(
        self, folder=None, backend="native", bits=4, limit=64, cache_size=4096
    ):
        super().__init__(folder, backend, bits, limit)
        self.limit = limit
        if not 0 <= cache_size <= 65536:
            raise ValueError("Invalid word cache size")
        token = self.tokenizer

        @functools.lru_cache(maxsize=cache_size)
        def lookup(word):
            return token.encode(word).ids

        self.lookup = lookup

    def ids(self, text):
        if not text.isascii() or _bad.search(text):
            return self.tokenizer.encode(text).ids
        out = []
        for match in _parts.finditer(text):
            part = match.group(0)
            if len(part) > 64:
                return self.tokenizer.encode(text).ids
            out.extend(self.lookup(part.lower()))
            if len(out) >= self.limit:
                return out[: self.limit]
        return out

    def one(self, text):
        ids = self.ids(text)
        if not any(ids):
            raise ValueError("Empty input")
        return self.encode_ids(ids)

    def clear_cache(self):
        self.lookup.cache_clear()
