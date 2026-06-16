import math
import random
from collections import Counter

import numpy as np
import torch


class FeatureTap:

    def __init__(self, model):
        self.feats = None
        last_lin = None
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                last_lin = mod
        assert last_lin is not None, "no Linear found"
        self.h = last_lin.register_forward_pre_hook(self._hook)

    def _hook(self, mod, inp):
        x = inp[0]
        if x.dim() == 3:
            f = x.mean(dim=0) if x.shape[0] < x.shape[1] else x.mean(dim=1)
        else:
            f = x
        self.feats = f.detach().float().cpu()

    def close(self):
        self.h.remove()


@torch.no_grad()
def pooled_features(model, imgs: torch.Tensor, bs=64):
    device = next(model.parameters()).device
    tap = FeatureTap(model)
    out = []
    for i in range(0, len(imgs), bs):
        model(imgs[i: i + bs].to(device))
        out.append(tap.feats)
    tap.close()
    return torch.cat(out).numpy()


def coral_distance(fa: np.ndarray, fb: np.ndarray, k: int = 64) -> float:
    both = np.concatenate([fa, fb], axis=0)
    mu = both.mean(0, keepdims=True)
    bc = both - mu
    _, _, vt = np.linalg.svd(bc, full_matrices=False)
    W = vt[: min(k, vt.shape[0])].T
    pa, pb = (fa - mu) @ W, (fb - mu) @ W
    ca = np.cov(pa, rowvar=False)
    cb = np.cov(pb, rowvar=False)
    kk = pa.shape[1]
    return float(np.sum((ca - cb) ** 2) / (4 * kk * kk))


def char_ngram_counts(corpus, n=3):
    c = Counter()
    for w in corpus:
        s = f"#{w}#"
        for i in range(len(s) - n + 1):
            c[s[i: i + n]] += 1
    return c


def js_divergence(corpus_a, corpus_b, n=2) -> float:
    rng = random.Random(42)
    m_sz = min(len(corpus_a), len(corpus_b))
    if m_sz == 0:
        return math.log(2)
    a = rng.sample(list(corpus_a), m_sz)
    b = rng.sample(list(corpus_b), m_sz)
    ca, cb = char_ngram_counts(a, n), char_ngram_counts(b, n)
    keys = set(ca) | set(cb)
    ta, tb = sum(ca.values()), sum(cb.values())
    if ta == 0 or tb == 0:
        return math.log(2)
    pa = np.array([ca.get(k, 0) / ta for k in keys]) + 1e-12
    pb = np.array([cb.get(k, 0) / tb for k in keys]) + 1e-12
    mm = (pa + pb) / 2
    return float(0.5 * np.sum(pa * np.log(pa / mm)) + 0.5 * np.sum(pb * np.log(pb / mm)))
