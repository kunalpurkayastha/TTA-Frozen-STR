import copy
import math

import numpy as np
import torch
from tqdm.auto import tqdm

from . import models as M
from .adapt import (set_bn_mode, snapshot_bn, restore_buffers_only,
                    eval_decode_episode)
from .ctc import greedy_ctc_decode
from .text import normalize_text, strip_spaces

SAR_RHO = 0.05
EATA_LAMBDA = 2000.0
N_FISHER = 300


def bn_affine_params(model):
    ps = []
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            if mod.weight is not None:
                ps.append(mod.weight)
            if mod.bias is not None:
                ps.append(mod.bias)
    return ps


def frame_entropy_per_line(logits):
    logp = torch.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(-1).mean(-1)


def e_margin_paper(charset):
    return 0.4 * math.log(len(charset) + 1)  # +1 = blank


def e_margin_ctc(model, lts, charset, q=70, ep_bs=8):
    device = next(model.parameters()).device
    model.eval()
    ents = []
    with torch.no_grad():
        for sel in M.line_batches(lts, bs=ep_bs):
            batch = M.collate_lines([lts[i] for i in sel]).to(device)
            lg = model(batch).float()
            ents.extend(frame_entropy_per_line(lg).cpu().tolist())
    return float(np.percentile(ents, q))


# Method step functions
def tent_step(model, opt, batch, charset, state):
    lg = model(batch).float()
    ent = frame_entropy_per_line(lg).mean()
    opt.zero_grad(set_to_none=True)
    ent.backward()
    opt.step()


def _log_keep(state, keep, ent):
    state["n_keep"] = state.get("n_keep", 0) + int(keep.sum())
    state["n_tot"] = state.get("n_tot", 0) + int(keep.numel())
    state["n_keep_paper"] = state.get("n_keep_paper", 0) + int(
        (ent < state["margin_paper"]).sum())


def sar_step(model, opt, batch, charset, state):
    params = state["params"]
    lg = model(batch).float()
    ent = frame_entropy_per_line(lg)
    keep = ent < state["margin"]
    _log_keep(state, keep, ent)
    if keep.sum() == 0:
        opt.zero_grad(set_to_none=True)
        return
    loss = ent[keep].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    with torch.no_grad():
        gnorm = torch.norm(torch.stack(
            [p.grad.norm() for p in params if p.grad is not None]))
        eps = []
        for p in params:
            e = (SAR_RHO * p.grad / (gnorm + 1e-12)) if p.grad is not None else None
            eps.append(e)
            if e is not None:
                p.add_(e)
    lg2 = model(batch).float()
    ent2 = frame_entropy_per_line(lg2)
    keep2 = ent2 < state["margin"]
    loss2 = ent2[keep2].mean() if keep2.sum() > 0 else ent2.sum() * 0.0
    opt.zero_grad(set_to_none=True)
    loss2.backward()
    with torch.no_grad():
        for p, e in zip(params, eps):
            if e is not None:
                p.sub_(e)  # descend from the original point
    opt.step()


def eata_step(model, opt, batch, charset, state):
    lg = model(batch).float()
    ent = frame_entropy_per_line(lg)
    keep = ent < state["margin"]
    _log_keep(state, keep, ent)
    if keep.sum() == 0:
        opt.zero_grad(set_to_none=True)
        return
    w = torch.exp(state["margin"] - ent[keep]).detach()
    loss = (w * ent[keep]).sum() / w.sum()
    reg = sum((f * (p - p0) ** 2).sum()
              for p, p0, f in zip(state["params"], state["theta0"], state["fisher"]))
    if "reg_at_step0" not in state:
        state["reg_at_step0"] = float((EATA_LAMBDA * reg).detach())
        state["loss_at_step0"] = float(loss.detach())
    loss = loss + EATA_LAMBDA * reg
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


METHODS = {
    "tent": {"step": tent_step, "bn_train": True},
    "sar": {"step": sar_step, "bn_train": False},
    "eata": {"step": eata_step, "bn_train": True},
}


def fisher_from_source(model, charset, source_items, word_tensor_fn):
    import torch.nn.functional as F
    device = next(model.parameters()).device
    crops = [word_tensor_fn(im) for im, _ in source_items[:N_FISHER]]
    params = bn_affine_params(model)
    for p in params:
        p.requires_grad_(True)
    fisher = [torch.zeros_like(p) for p in params]
    model.train()
    set_bn_mode(model, False)
    n_used = 0
    for s in tqdm(range(len(crops)), desc="EATA Fisher (source crops)",
                  unit="crop", mininterval=2, leave=False):
        batch = crops[s].unsqueeze(0).to(device)
        lg = model(batch).float()
        pr = torch.softmax(lg, dim=-1)
        with torch.no_grad():
            y = greedy_ctc_decode(pr[0].cpu(), charset, blank=0)
        if not (1 <= len(y) <= lg.shape[1]):
            continue
        ids = torch.tensor([charset.index(c) + 1 for c in y])
        logp = torch.log_softmax(lg, dim=-1).permute(1, 0, 2)
        loss = F.ctc_loss(logp, ids.unsqueeze(0).to(device),
                          torch.tensor([lg.shape[1]]), torch.tensor([len(ids)]),
                          blank=0, zero_infinity=True)
        model.zero_grad(set_to_none=True)
        loss.backward()
        for f, p in zip(fisher, params):
            if p.grad is not None:
                f += p.grad.detach() ** 2
        n_used += 1
    for f in fisher:
        f /= max(1, n_used)
    for p in params:
        p.requires_grad_(False)
    model.eval()
    return fisher, n_used


def run_published_method(model, base_state, charset, lts, refs, name, src_bn,
                         margin_ctc, source_items=None, word_tensor_fn=None,
                         k_checkpoints=(1, 3, 5, 10), lr=1e-3, ep_bs=8):
    from .text import cer_ci, cer
    device = next(model.parameters()).device
    spec = METHODS[name]
    k_max = max(k_checkpoints)
    n_items = len(lts)
    hyps_eval = {K: [None] * n_items for K in k_checkpoints}
    hyps_canon = {K: [None] * n_items for K in k_checkpoints} if name == "tent" else None
    state = {"margin": margin_ctc, "margin_paper": e_margin_paper(charset)}
    if name == "eata":
        model.load_state_dict(base_state)
        fisher, n_f = fisher_from_source(model, charset, source_items, word_tensor_fn)
        state["fisher"] = fisher
        state["n_fisher_samples"] = n_f
    for sel in tqdm(M.line_batches(lts, bs=ep_bs), desc=f"{name} episodes",
                    unit="ep", mininterval=2, leave=False):
        model.load_state_dict(base_state)  # restores source BN buffers too
        params = bn_affine_params(model)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr)
        state["params"] = params
        if name == "eata":
            state["theta0"] = [p.detach().clone() for p in params]
        model.train()
        set_bn_mode(model, spec["bn_train"])
        batch = M.collate_lines([lts[i] for i in sel]).to(device)
        for k in range(1, k_max + 1):
            spec["step"](model, opt, batch, charset, state)
            if k in k_checkpoints:
                cur_bn = snapshot_bn(model)
                restore_buffers_only(model, src_bn)  # adapted affines KEPT
                hy = eval_decode_episode(model, [lts[i] for i in sel], charset)
                for j, i in enumerate(sel):
                    hyps_eval[k][i] = hy[j]
                restore_buffers_only(model, cur_bn)
                if name == "tent":
                    model.train()
                    set_bn_mode(model, True)
                    with torch.no_grad():
                        lgc = model(batch).float().cpu()
                    restore_buffers_only(model, cur_bn)
                    hc = [greedy_ctc_decode(torch.softmax(lgc[j], -1), charset, blank=0)
                          for j in range(len(sel))]
                    for j, i in enumerate(sel):
                        hyps_canon[k][i] = strip_spaces(normalize_text(hc[j]))
                model.train()
                set_bn_mode(model, spec["bn_train"])
        for p in params:
            p.requires_grad_(False)
    out = {"decode_label": "eval-mode decode with SOURCE BN buffers restored"}
    for K in k_checkpoints:
        stats = cer_ci(refs, hyps_eval[K])
        out[f"K{K}"] = {**stats, "per_item": [float(cer(r, h))
                                              for r, h in zip(refs, hyps_eval[K])]}
        if hyps_canon:
            out[f"K{K}"]["canonical_batchstat_decode"] = cer_ci(refs, hyps_canon[K])
    if name == "eata":
        out["n_fisher_samples"] = state["n_fisher_samples"]
        out["reg_at_step0"] = state.get("reg_at_step0")
        out["entropy_loss_at_step0"] = state.get("loss_at_step0")
    if state.get("n_tot"):
        out["filter_acceptance"] = {
            "ctc_calibrated_margin": state["margin"],
            "paper_margin": state["margin_paper"],
            "acceptance_rate_ctc": state["n_keep"] / state["n_tot"],
            "acceptance_rate_paper_margin": state["n_keep_paper"] / state["n_tot"]}
    return out
