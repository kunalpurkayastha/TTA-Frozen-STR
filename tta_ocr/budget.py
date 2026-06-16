import numpy as np
import torch
from tqdm.auto import tqdm

from . import models as M
from .ctc import ctc_beam_lm, nbest_labels
from .text import normalize_text, strip_spaces, cer

LM_GRID = ((0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.2, 0.6), (0.4, 0.6),
           (0.6, 0.6), (1.0, 0.6))


def shapley(E0, Ef, El, Eb):
    pf = 0.5 * ((E0 - Ef) + (El - Eb))
    pl_ = 0.5 * ((E0 - El) + (Ef - Eb))
    return {"phi_feat": pf, "phi_lang": pl_, "residual": Eb,
            "interaction": (E0 - Ef) - (El - Eb)}


def shapley_ci(per_item: dict, n_boot=1000, seed=0):
    keys = ["E0", "E_feat", "E_lang", "E_both"]
    arrs = {k: np.array(per_item[k]) for k in keys}
    n = len(arrs["E0"])
    rng = np.random.default_rng(seed)
    stats = {"phi_feat": [], "phi_lang": [], "residual": [], "interaction": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = {k: float(arrs[k][idx].mean()) for k in keys}
        s = shapley(m["E0"], m["E_feat"], m["E_lang"], m["E_both"])
        for k in stats:
            stats[k].append(s[k])
    point = shapley(*[float(arrs[k].mean()) for k in keys])
    out = {}
    for k, v in stats.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = {"point": point[k], "ci_lo": float(lo), "ci_hi": float(hi)}
    return out


def crnn_eval_lines(model, charset, lts, refs, lm=None, decode="greedy",
                    alpha=0.6, beta=0.6, bs=8):
    model.eval()
    lgs = M.crnn_logits_lines(model, lts, bs=bs)
    if lm is not None:
        hyps = [ctc_beam_lm(torch.softmax(lg, -1).numpy(), charset, lm, beam=12,
                            alpha=alpha, beta=beta)
                for lg in tqdm(lgs, desc="beam+LM decode", unit="line",
                               mininterval=2, leave=False)]
    elif decode == "beam":
        cands = [nbest_labels(torch.softmax(lg, -1).numpy(), charset, k=1, beam=12)
                 for lg in tqdm(lgs, desc="beam decode", unit="line",
                                mininterval=2, leave=False)]
        hyps = [c[0] if c else "" for c in cands]
    else:
        hyps = M.greedy_decode_ctc(lgs, charset)
    hyps = [strip_spaces(normalize_text(h)) for h in hyps]
    per_item = [cer(r, h) for r, h in zip(refs, hyps)]
    return float(np.mean(per_item)), per_item, hyps


def crnn_eval_words(model, charset, wts, refs, lm=None, decode="greedy",
                    alpha=0.6, beta=0.6, bs=64):
    model.eval()
    lgs = M.crnn_logits_words(model, wts, bs=bs)
    lgs = [lgs[i] for i in range(lgs.shape[0])]
    if lm is not None:
        hyps = [ctc_beam_lm(torch.softmax(lg, -1).numpy(), charset, lm, beam=12,
                            alpha=alpha, beta=beta)
                for lg in tqdm(lgs, desc="beam+LM decode", unit="word",
                               mininterval=2, leave=False)]
    elif decode == "beam":
        cands = [nbest_labels(torch.softmax(lg, -1).numpy(), charset, k=1, beam=12)
                 for lg in tqdm(lgs, desc="beam decode", unit="word",
                                mininterval=2, leave=False)]
        hyps = [c[0] if c else "" for c in cands]
    else:
        hyps = M.greedy_decode_ctc(lgs, charset)
    hyps = [strip_spaces(normalize_text(h)) for h in hyps]
    per_item = [cer(r, h) for r, h in zip(refs, hyps)]
    return float(np.mean(per_item)), per_item, hyps


def sweep_lm_weights(model, charset, sweep_lts, sweep_refs, lm, basis="line",
                     verbose=True):
    evalf = crnn_eval_lines if basis == "line" else crnn_eval_words
    sweep = {}
    for a, b_ in LM_GRID:
        if a == 0.0:
            c_s, _, _ = evalf(model, charset, sweep_lts, sweep_refs, decode="beam")
        else:
            c_s, _, _ = evalf(model, charset, sweep_lts, sweep_refs,
                              lm=lm, alpha=a, beta=b_)
        sweep[f"a{a}_b{b_}"] = c_s
        if verbose:
            print(f"  LM sweep alpha={a} beta={b_}: CER={c_s:.4f}", flush=True)
    a_star, b_star = LM_GRID[int(np.argmin(list(sweep.values())))]
    return a_star, b_star, sweep
