import math
from collections import Counter


class CharLM:

    def __init__(self, corpus, n=5):
        self.n = n
        self.counts = [Counter() for _ in range(n + 1)]  # counts[k] = k-gram counts
        for w in corpus:
            s = "#" + w + "#"
            for k in range(1, n + 1):
                for i in range(len(s) - k + 1):
                    self.counts[k][s[i: i + k]] += 1
        self.totals = [sum(c.values()) or 1 for c in self.counts]

    def logp_next(self, prefix: str, ch: str) -> float:
        ctx = "#" + prefix
        for k in range(self.n, 0, -1):
            c = ctx[-(k - 1):] + ch if k > 1 else ch
            hi = self.counts[k].get(c, 0)
            if hi > 0:
                lo_ctx = ctx[-(k - 1):] if k > 1 else ""
                denom = self.counts[k - 1].get(lo_ctx, self.totals[0]) if k > 1 else self.totals[1]
                return math.log(hi / max(denom, 1)) - 0.69 * (self.n - k)  # backoff penalty
        return math.log(1e-7)

    def logp_end(self, prefix: str) -> float:
        return self.logp_next(prefix, "#")

    def nll_per_char(self, text: str) -> float:
        if not text:
            return float("inf")
        return -sum(self.logp_next(text[:i], c) for i, c in enumerate(text)) / len(text)
