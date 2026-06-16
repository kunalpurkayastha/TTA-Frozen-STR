import torch
from tqdm.auto import tqdm

from .text import normalize_text, strip_spaces
from . import models as M


# BN state handling
def set_bn_mode(model, training: bool):
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.train(training)


def snapshot_bn(model):
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            state[name] = (mod.running_mean.clone(), mod.running_var.clone(),
                           mod.weight.detach().clone(), mod.bias.detach().clone(),
                           mod.momentum)
    return state


def restore_bn(model, state):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            rm, rv, w, b, mom = state[name]
            mod.running_mean.copy_(rm)
            mod.running_var.copy_(rv)
            with torch.no_grad():
                mod.weight.copy_(w)
                mod.bias.copy_(b)
            mod.momentum = mom


def restore_buffers_only(model, snap):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            rm, rv = snap[name][0], snap[name][1]
            mod.running_mean.copy_(rm)
            mod.running_var.copy_(rv)


def affine_params(model):
    ps = []
    for mod in model.modules():
        if isinstance(mod, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm)):
            if mod.weight is not None:
                ps.append(mod.weight)
            if mod.bias is not None:
                ps.append(mod.bias)
    return ps


# Primary operator
class AffineAdapt:

    def __init__(self, model, lr=1e-3):
        self.model = model
        self.params = affine_params(model)
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.needs_train_mode = any(isinstance(m, torch.nn.RNNBase)
                                    for m in model.modules())
        self.set_operator_mode()

    def set_operator_mode(self):
        if self.needs_train_mode:
            self.model.train()
            set_bn_mode(self.model, False)      # BN eval: source stats
            for mod in self.model.modules():    # belt-and-braces: no dropout
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
        else:
            self.model.eval()

    def step(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()

    def close(self):
        for p in self.params:
            p.requires_grad_(False)
        self.model.eval()

    def n_params(self):
        return int(sum(p.numel() for p in self.params))


# AdaBN (stats recompute lever; harms on all tested real domains — kept as arm)
def adabn_recompute_lines(model, lts, passes=2, bs=8, device=None):
    device = device or next(model.parameters()).device
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative moving average
    model.train()
    with torch.no_grad():
        for _ in range(passes):
            for sel in tqdm(M.line_batches(lts, bs=bs), desc="AdaBN recompute",
                            unit="batch", mininterval=2, leave=False):
                model(M.collate_lines([lts[i] for i in sel]).to(device))
    model.eval()


def adabn_recompute_words(model, wts, passes=2, bs=64, device=None):
    device = device or next(model.parameters()).device
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None
    model.train()
    with torch.no_grad():
        for _ in range(passes):
            for i in tqdm(range(0, len(wts), bs), desc="AdaBN recompute",
                          unit="batch", mininterval=2, leave=False):
                model(torch.stack(wts[i: i + bs]).to(device))
    model.eval()


# Episodic harness (CRNN lines)
def eval_decode_episode(model, lts, charset, bs=8):
    model.eval()
    with torch.no_grad():
        lgs = M.crnn_logits_lines(model, lts, bs=bs)
    return [strip_spaces(normalize_text(h)) for h in M.greedy_decode_ctc(lgs, charset)]


def episodic_adapt_lines(model, reset_fn, lts, charset, objective,
                         k_checkpoints=(1, 3, 5, 10), lr=1e-3, ep_bs=8):
    device = next(model.parameters()).device
    k_max = max(k_checkpoints)
    hyps = {K: [None] * len(lts) for K in k_checkpoints}
    for sel in tqdm(M.line_batches(lts, bs=ep_bs),
                    desc=f"adapt lines K={k_max}", unit="ep",
                    mininterval=2, leave=False):
        reset_fn()
        ad = AffineAdapt(model, lr=lr)
        batch = M.collate_lines([lts[i] for i in sel]).to(device)
        for k in range(1, k_max + 1):
            lg = model(batch).float()
            ad.step(objective(lg))
            if k in k_checkpoints:
                src_mode_bn = snapshot_bn(model)
                hy = eval_decode_episode(model, [lts[i] for i in sel], charset)
                restore_buffers_only(model, src_mode_bn)
                for j, i in enumerate(sel):
                    hyps[k][i] = hy[j]
                ad.set_operator_mode()
        ad.close()
    reset_fn()
    return hyps


# Episodic harness (word crops; CRNN or AR models)
def episodic_adapt_words(model, reset_fn, wts, charset, objective, arch="crnn",
                         k_checkpoints=(1, 3, 5, 10), lr=1e-3, ep_bs=32):
    device = next(model.parameters()).device
    k_max = max(k_checkpoints)
    hyps = {K: [None] * len(wts) for K in k_checkpoints}
    order = list(range(len(wts)))
    for s in tqdm(range(0, len(order), ep_bs),
                  desc=f"adapt words[{arch}] K={k_max}", unit="ep",
                  mininterval=2, leave=False):
        sel = order[s: s + ep_bs]
        reset_fn()
        ad = AffineAdapt(model, lr=lr)
        batch = torch.stack([wts[i] for i in sel]).to(device)
        for k in range(1, k_max + 1):
            lg = model(batch).float()
            ad.step(objective(lg))
            if k in k_checkpoints:
                model.eval()
                with torch.no_grad():
                    if arch == "crnn":
                        lgs = model(batch).float().cpu()
                        hy = M.greedy_decode_ctc(list(lgs), charset)
                    else:
                        hy = M.ar_decode(model, batch.cpu())
                for j, i in enumerate(sel):
                    hyps[k][i] = strip_spaces(normalize_text(hy[j]))
                ad.set_operator_mode()
        ad.close()
    reset_fn()
    return hyps
