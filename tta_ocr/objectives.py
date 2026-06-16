import numpy as np
import torch
import torch.nn.functional as F

from .ctc import (per_frame_entropy, fb_marginal_entropy, nbest_labels,
                  ctc_loglik)

CONTRIB = {"n_contrib": None, "n_items": None}


def beam_renyi_entropy(logits: torch.Tensor, charset: str, alpha: float = 0.5,
                       k: int = 8, tau: float = 1.0, blank: int = 0) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)  # (B, T, C)
    losses = []
    for b in range(logits.shape[0]):
        cands = nbest_labels(logp[b].exp().detach().cpu().numpy(), charset, k, blank=blank)
        scores = [s for s in (ctc_loglik(logp[b], y, charset, blank) for y in cands)
                  if s is not None]
        if len(scores) < 2:
            continue
        s = torch.stack(scores)
        q = F.softmax(s / tau, dim=0)
        losses.append((1.0 / (1.0 - alpha)) * torch.log((q ** alpha).sum() + 1e-12))
    CONTRIB["n_contrib"], CONTRIB["n_items"] = len(losses), int(logits.shape[0])
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def margin_loss(logits: torch.Tensor, charset: str, k: int = 8, blank: int = 0) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    losses = []
    for b in range(logits.shape[0]):
        cands = nbest_labels(logp[b].exp().detach().cpu().numpy(), charset, k, blank=blank)
        scores = [s for s in (ctc_loglik(logp[b], y, charset, blank) for y in cands)
                  if s is not None]
        if len(scores) < 2:
            continue
        s = torch.stack(scores)
        losses.append(-(s[0] - torch.logsumexp(s[1:], dim=0)))
    CONTRIB["n_contrib"], CONTRIB["n_items"] = len(losses), int(logits.shape[0])
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def per_frame_with_mitigation(logits: torch.Tensor, kind: str, blank: int = 0,
                              temp: float = 2.0, lam_b: float = 1.0,
                              beta_prior: float = 0.65, gamma: float = 1.0,
                              lam_mcc: float = 1.0) -> torch.Tensor:
    if kind == "temperature":
        logits = logits / temp
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    ent = -(p * logp).sum(-1)  # (B, T)
    if kind == "confident_downweight":
        w = (1.0 - p.max(-1).values).clamp_min(0) ** gamma
        loss = (w * ent).sum() / w.sum().clamp_min(1e-6)
    else:
        loss = ent.mean()
    if kind == "blank_reg":
        loss = loss + lam_b * F.relu(p[..., blank].mean() - beta_prior)
    if kind == "mcc":
        B, T, C = p.shape
        pb = p[..., blank: blank + 1]
        nb = torch.cat([p[..., :blank], p[..., blank + 1:]], dim=-1)
        q = nb / (1.0 - pb).clamp_min(1e-6)
        qf = q.reshape(B * T, C - 1)
        Cm = qf.t() @ qf / qf.shape[0]
        off = (Cm.abs().sum() - Cm.diag().abs().sum()) / ((C - 1) * (C - 2))
        loss = loss + lam_mcc * off
    return loss


OBJECTIVE_NAMES = ("per_frame", "fb_marginal", "beam_renyi_a05", "beam_renyi_a2",
                   "margin", "pf_temperature", "pf_blank_reg", "pf_mcc",
                   "pf_confident_downweight")


def make_objective(name: str, charset: str, basis: str = "line"):
    cap = 80 if basis == "line" else 24
    if name == "per_frame":
        return per_frame_entropy
    if name == "fb_marginal":
        return lambda lg: fb_marginal_entropy(lg, charset, max_label_len=cap)
    if name == "beam_renyi_a05":
        return lambda lg: beam_renyi_entropy(lg, charset, alpha=0.5)
    if name == "beam_renyi_a2":
        return lambda lg: beam_renyi_entropy(lg, charset, alpha=2.0)
    if name == "margin":
        return lambda lg: margin_loss(lg, charset)
    if name.startswith("pf_"):
        kind = name[3:]
        return lambda lg: per_frame_with_mitigation(lg, kind)
    raise ValueError(name)
