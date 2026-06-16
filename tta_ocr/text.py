import re
import unicodedata

import numpy as np

_DE_TRANS = {ord("ä"): "ae", ord("ö"): "oe", ord("ü"): "ue", ord("ß"): "ss",
             ord("Ä"): "ae", ord("Ö"): "oe", ord("Ü"): "ue"}


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_DE_TRANS).lower()
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_spaces(s: str) -> str:
    return s.replace(" ", "")


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return float(len(hyp) > 0)
    dp = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, dp[0] = dp[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(dp[j] + 1, dp[j - 1] + 1, prev + (r != h))
            prev, dp[j] = dp[j], cur
    return dp[-1] / len(ref)


def mean_cer(refs, hyps) -> float:
    return float(np.mean([cer(r, h.lower()) for r, h in zip(refs, hyps)]))


def cer_ci(refs, hyps, n_boot=1000, seed=0):
    per = np.array([cer(r, h.lower()) for r, h in zip(refs, hyps)])
    rng = np.random.default_rng(seed)
    boots = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"cer": float(per.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n": len(per)}


def word_accuracy(refs, hyps) -> float:
    return float(np.mean([r == h.lower() for r, h in zip(refs, hyps)]))


def ned(ref: str, hyp: str) -> float:
    if not ref and not hyp:
        return 0.0
    m = max(len(ref), len(hyp))
    if not ref:
        return len(hyp) / m
    dp = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, dp[0] = dp[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(dp[j] + 1, dp[j - 1] + 1, prev + (r != h))
            prev, dp[j] = dp[j], cur
    return dp[-1] / m


def char_accuracy(refs, hyps) -> float:
    return float(np.mean([max(0.0, 1.0 - cer(r, h.lower()))
                          for r, h in zip(refs, hyps)]))


def metric_suite(refs, hyps, n_boot=1000, seed=0):
    out = cer_ci(refs, hyps, n_boot=n_boot, seed=seed)
    out["one_minus_ned"] = float(np.mean([1.0 - ned(r, h.lower())
                                          for r, h in zip(refs, hyps)]))
    out["char_accuracy"] = char_accuracy(refs, hyps)
    out["accuracy"] = word_accuracy(refs, hyps)
    return out
