import copy

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from . import models as M
from .adapt import set_bn_mode
from .augment import augment
from .ctc import greedy_ctc_decode
from .text import normalize_text, strip_spaces, ned, cer


# parameter scopes
def _crnn_params(model, scope):
    named = list(model.named_parameters())
    if scope == "norm":
        sel = []
        for mod in model.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                sel += [mod.weight, mod.bias]
        return sel
    if scope == "full":
        return [p for p in model.parameters()]
    # "decoder" (default): BN affine + recurrent + linear head
    sel = []
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            sel += [mod.weight, mod.bias]
    rnn_head = [p for n, p in named if any(
        k in n.lower() for k in ("rnn", "lstm", "linear", "fc", "head",
                                  "classifier", "embedding"))]
    # de-dup by identity
    seen = {id(p) for p in sel}
    for p in rnn_head:
        if id(p) not in seen:
            sel.append(p)
            seen.add(id(p))
    return sel


def _ar_params(model, scope):
    norm = []
    for mod in model.modules():
        if isinstance(mod, (torch.nn.LayerNorm,
                            torch.nn.modules.batchnorm._BatchNorm)):
            if mod.weight is not None:
                norm.append(mod.weight)
            if mod.bias is not None:
                norm.append(mod.bias)
    if scope == "full":
        return [p for p in model.parameters()]
    if scope == "decoder":
        return [p for n, p in model.named_parameters()
                if not any(k in n.lower()
                           for k in ("encoder", "vision", "backbone"))]
    return norm  # "norm" default


def select_params(arch, model, scope):
    ps = _crnn_params(model, scope) if arch == "crnn" else _ar_params(model, scope)
    return [p for p in ps if p is not None]


# decode + confidence (no grad) — greedy throughout for speed
@torch.no_grad()
def _decode_conf_crnn(model, tensors, charset, basis, bs):
    model.eval()
    if basis == "line":
        lgs = M.crnn_logits_lines(model, tensors, bs=bs)
    else:
        lgs = list(M.crnn_logits_words(model, tensors, bs=max(bs, 64)))
    hyps, confs = [], []
    for lg in lgs:
        pr = torch.softmax(lg, dim=-1)
        hyps.append(strip_spaces(normalize_text(greedy_ctc_decode(pr, charset))))
        confs.append(float(pr.max(dim=-1).values.mean()))
    return hyps, confs


@torch.no_grad()
def _decode_conf_ar(model, tensors, charset, bs):
    model.eval()
    device = next(model.parameters()).device
    tok = M.unwrap(model).tokenizer
    hyps, confs = [], []
    stack = torch.stack(tensors)
    for i in range(0, len(stack), bs):
        p = model(stack[i:i + bs].to(device)).softmax(-1)
        labels, probs = tok.decode(p)
        for lab, pr in zip(labels, probs):
            hyps.append(strip_spaces(normalize_text(lab)))
            confs.append(float(pr.mean()) if len(pr) else 0.0)
    return hyps, confs


def decode_conf(arch, model, tensors, charset, basis, bs):
    if arch == "crnn":
        return _decode_conf_crnn(model, tensors, charset, basis, bs)
    return _decode_conf_ar(model, tensors, charset, bs)


@torch.no_grad()
def consistency_score(arch, model, tensors, charset, basis, bs, max_n=512,
                      seed=0):
    idx = list(range(len(tensors)))
    if len(idx) > max_n:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(tensors), max_n, replace=False).tolist())
    sub = [tensors[i] for i in idx]
    clean, _ = decode_conf(arch, model, sub, charset, basis, bs)
    torch.manual_seed(seed)
    aug = [augment(t.unsqueeze(0), strength=0.5)[0] for t in sub]
    augd, _ = decode_conf(arch, model, aug, charset, basis, bs)
    return float(np.mean([1.0 - ned(a, b) for a, b in zip(clean, augd)]))


# losses
def _ctc_sup_loss(logits, lengths_frac, pseudo_ids, blank=0):
    T = logits.shape[1]
    logp = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
    sel = [b for b, ids in enumerate(pseudo_ids)
           if len(ids) >= 1 and len(ids) <= max(1, int(round(T * lengths_frac[b])))]
    if not sel:
        return None
    in_len = torch.tensor([max(1, int(round(T * lengths_frac[b]))) for b in sel],
                          dtype=torch.long)
    tg = torch.cat([pseudo_ids[b] for b in sel]).to(logits.device)
    tg_len = torch.tensor([len(pseudo_ids[b]) for b in sel], dtype=torch.long)
    return F.ctc_loss(logp[:, sel], tg, in_len, tg_len, blank=blank,
                      zero_infinity=True)


def _ar_sup_loss(logits, pseudo_ids_padded, pad_id):
    L = min(logits.shape[1], pseudo_ids_padded.shape[1])
    if L < 1:
        return None
    lg = logits[:, :L].reshape(-1, logits.shape[-1])
    tg = pseudo_ids_padded[:, :L].reshape(-1)
    if (tg != pad_id).sum() == 0:
        return None
    return F.cross_entropy(lg, tg, ignore_index=pad_id)


def _entropy_diversity_ctc(logits, blank=0, frame_mask=None):
    p = F.softmax(logits, dim=-1)                       # (B,T,C)
    pb = p[..., blank:blank + 1]
    nb = torch.cat([p[..., :blank], p[..., blank + 1:]], dim=-1)
    q = nb / (1.0 - pb).clamp_min(1e-6)                 # (B,T,C-1)
    ent_per = -(q * (q + 1e-9).log()).sum(-1)           # (B,T)
    if frame_mask is not None:
        m = frame_mask.to(q.dtype)
        ent = (ent_per * m).sum() / m.sum().clamp_min(1.0)
        qflat = q[frame_mask]                           # (Nvalid, C-1)
    else:
        ent = ent_per.mean()
        qflat = q.reshape(-1, q.shape[-1])
    qbar = qflat.mean(0)
    div = -(qbar * (qbar + 1e-9).log()).sum()           # high = diverse
    return ent, div


def _entropy_diversity_ar(logits):
    p = F.softmax(logits, dim=-1)                       # (B,L,C)
    ent = -(p * (p + 1e-9).log()).sum(-1).mean()
    pbar = p.reshape(-1, p.shape[-1]).mean(0)
    div = -(pbar * (pbar + 1e-9).log()).sum()
    return ent, div


# the engine
def self_train_adapt(arch, model, charset, tensors, basis,
                     scope=None, epochs=5, lr=None, bs=None,
                     conf_quantile=0.5, w_pl=1.0, w_ent=0.3, w_div=0.3,
                     w_aug=1.0, blank=0, seed=42,
                     anchor_quantile=0.75, anchor_drift_max=0.05,
                     select_margin=0.02, keep_conf=0.0):
    device = next(model.parameters()).device
    if scope is None:
        scope = "decoder" if arch == "crnn" else "norm"
    if lr is None:
        lr = 1e-3 if arch == "crnn" else 1e-4
    if bs is None:
        bs = 8 if basis == "line" else 32
    tok = getattr(M.unwrap(model), "tokenizer", None)
    pad_id = getattr(tok, "pad_id", None) if arch != "crnn" else None

    frozen_state = copy.deepcopy(model.state_dict())

    # epoch-0 = frozen baseline candidate (do-no-harm floor)
    hyps0, conf0 = decode_conf(arch, model, tensors, charset, basis, bs)
    nonempty0 = float(np.mean([len(h) > 0 for h in hyps0]))
    score0 = consistency_score(arch, model, tensors, charset, basis, bs)
    n_anchor = max(1, int(round((1.0 - anchor_quantile) * len(hyps0))))
    anchor_idx = list(np.argsort(conf0)[::-1][:n_anchor])
    best = {"epoch": 0, "score": score0,
            "state": copy.deepcopy(frozen_state), "hyps": hyps0}
    info = {"scope": scope, "epochs": epochs, "lr": lr, "bs": bs,
            "conf_quantile": conf_quantile,
            "selector": "aug-consistency ranking, frozen-anchor drift-guarded, "
                        "margin-gated vs frozen",
            "anchor_quantile": anchor_quantile, "anchor_drift_max": anchor_drift_max,
            "select_margin": select_margin, "keep_conf": keep_conf,
            "frozen_consistency": score0,
            "frozen_conf_mean": float(np.mean(conf0)), "n_anchors": n_anchor,
            "weights": {"pl": w_pl, "ent": w_ent, "div": w_div, "aug": w_aug},
            "n_adapted_params": int(sum(p.numel()
                                        for p in select_params(arch, model, scope))),
            "epoch_scores": [{"epoch": 0, "score": score0,
                              "conf": float(np.mean(conf0)),
                              "nonempty": nonempty0, "anchor_drift": 0.0,
                              "selected": False}],
            "frozen_nonempty": nonempty0}

    params = select_params(arch, model, scope)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    has_rnn = any(isinstance(m, torch.nn.RNNBase) for m in model.modules())

    def set_train_mode():
        if has_rnn:                       # cuDNN backward needs train mode
            model.train()
            set_bn_mode(model, False)     # BN eval = source stats
            for mod in model.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
        else:
            model.eval()                  # AR: eval (det. + no list-return crash)

    n = len(tensors)
    order = list(range(n))
    rng = np.random.default_rng(seed)
    idx_batches = (M.line_batches(tensors, bs=bs) if (arch == "crnn" and basis == "line")
                   else None)

    for ep in range(1, epochs + 1):
        # refresh pseudo-labels from the current model
        hyps, confs = decode_conf(arch, model, tensors, charset, basis, bs)
        thr = float(np.quantile(confs, conf_quantile))
        confident = np.array(confs) >= thr
        if arch == "crnn":
            pseudo_ids = [torch.tensor([charset.index(c) + 1 for c in h
                                        if c in charset], dtype=torch.long)
                          for h in hyps]
        else:
            enc = [tok.encode([h], device)[0] if h else
                   tok.encode([""], device)[0] for h in hyps]   # (Li,)
        # build batches (width-bucketed for lines, else shuffled fixed-size)
        if idx_batches is not None:
            batches = idx_batches
        else:
            rng.shuffle(order)
            batches = [order[s:s + bs] for s in range(0, n, bs)]

        set_train_mode()
        for sel in tqdm(batches, desc=f"selftrain[{arch}] ep{ep}/{epochs}",
                        unit="batch", mininterval=2, leave=False):
            if arch == "crnn" and basis == "line":
                batch = M.collate_lines([tensors[i] for i in sel]).to(device)
                W = batch.shape[-1]
                fracs = [tensors[i].shape[-1] / W for i in sel]
            else:
                batch = torch.stack([tensors[i] for i in sel]).to(device)
                fracs = [1.0] * len(sel)
            # view 0 = clean (weight 1), view 1 = strong-aug (weight w_aug)
            views = [(batch, 1.0)]
            if w_aug > 0:
                views.append((augment(batch, strength=1.0), w_aug))
            ent = div = None
            sup = batch.new_zeros(())
            for vi, (view, vw) in enumerate(views):
                logits = model(view).float()
                if arch == "crnn":
                    pid = [pseudo_ids[i] if confident[i] else
                           torch.empty(0, dtype=torch.long) for i in sel]
                    s = _ctc_sup_loss(logits, fracs, pid, blank)
                    if vi == 0:
                        mask = None
                        if basis == "line":
                            T = logits.shape[1]
                            mask = torch.zeros(len(sel), T, dtype=torch.bool,
                                               device=device)
                            for r, f in enumerate(fracs):
                                mask[r, :max(1, int(round(T * f)))] = True
                        ent, div = _entropy_diversity_ctc(logits, blank, mask)
                else:
                    Lmax = max((len(enc[i]) - 1) for i in sel) if sel else 1
                    Lmax = max(1, Lmax)
                    tgt = torch.full((len(sel), Lmax), pad_id, dtype=torch.long,
                                     device=device)
                    for r, i in enumerate(sel):
                        if confident[i] and len(enc[i]) > 1:
                            body = enc[i][1:]               # drop BOS
                            tgt[r, :len(body)] = body
                    s = _ar_sup_loss(logits, tgt, pad_id)
                    if vi == 0:
                        ent, div = _entropy_diversity_ar(logits)
                if s is not None:
                    sup = sup + vw * s
            loss = w_ent * ent - w_div * div + w_pl * sup
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        ep_hyps, ep_conf = decode_conf(arch, model, tensors, charset, basis, bs)
        ne = float(np.mean([len(h) > 0 for h in ep_hyps]))
        drift = float(np.mean([ned(ep_hyps[i], hyps0[i]) for i in anchor_idx]))
        collapsed = ne < 0.9 * nonempty0
        disq = collapsed or drift > anchor_drift_max
        cons = consistency_score(arch, model, tensors, charset, basis, bs)
        eligible = (not disq) and (cons >= score0 + select_margin)
        sel_score = cons if eligible else -1e9
        rec = {"epoch": ep, "score": cons, "conf": float(np.mean(ep_conf)),
               "nonempty": ne, "anchor_drift": drift, "collapsed": bool(collapsed),
               "disqualified": bool(disq), "eligible": bool(eligible),
               "margin": float(cons - score0), "selected": False,
               "pl_coverage": float(confident.mean())}
        if sel_score > best["score"]:
            best = {"epoch": ep, "score": sel_score,
                    "state": copy.deepcopy(model.state_dict()), "hyps": ep_hyps}
        info["epoch_scores"].append(rec)

    model.load_state_dict(best["state"])
    model.eval()
    info["selected_epoch"] = best["epoch"]
    for r in info["epoch_scores"]:
        r["selected"] = (r["epoch"] == best["epoch"])
    final = best["hyps"]
    n_gated = 0
    if keep_conf > 0 and best["epoch"] != 0:
        final = []
        for i in range(len(tensors)):
            if conf0[i] >= keep_conf:
                final.append(hyps0[i]); n_gated += 1
            else:
                final.append(best["hyps"][i])
    info["n_kept_frozen_by_gate"] = n_gated
    return final, info


# GT-supervised parameter-efficient adaptation
def supervised_adapt(arch, model, charset, train_tensors, train_refs, basis,
                     scope=None, epochs=8, lr=None, bs=None, w_aug=1.0,
                     val_frac=0.1, blank=0, seed=42,
                     test_tensors=None, test_refs=None):
    device = next(model.parameters()).device
    if scope is None:
        scope = "decoder"
    if lr is None:
        lr = 1e-3 if arch == "crnn" else 1e-4
    if bs is None:
        bs = 8 if basis == "line" else 32
    tok = getattr(M.unwrap(model), "tokenizer", None)
    pad_id = getattr(tok, "pad_id", None) if arch != "crnn" else None

    # train / val split (val for label-based epoch selection)
    n = len(train_tensors)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(val_frac * n)))
    val_idx = list(perm[:n_val])
    tr_idx = list(perm[n_val:])
    va_t = [train_tensors[i] for i in val_idx]
    va_r = [train_refs[i] for i in val_idx]

    if arch == "crnn":
        gt_ids = [torch.tensor([charset.index(c) + 1 for c in r if c in charset],
                               dtype=torch.long) for r in train_refs]
    else:
        gt_enc = [tok.encode([r], device)[0] for r in train_refs]

    frozen_state = copy.deepcopy(model.state_dict())
    params = select_params(arch, model, scope)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    has_rnn = any(isinstance(m, torch.nn.RNNBase) for m in model.modules())

    def set_train_mode():
        if has_rnn:
            model.train()
            set_bn_mode(model, False)
            for mod in model.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
        else:
            model.eval()

    def val_cer():
        hyps, _ = decode_conf(arch, model, va_t, charset, basis, bs)
        return float(np.mean([ned(r, h) for r, h in zip(va_r, hyps)]))

    def _diag_test_cer():
        if test_tensors is None:
            return None
        hyps, _ = decode_conf(arch, model, test_tensors, charset, basis, bs)
        return float(np.mean([cer(r, h) for r, h in zip(test_refs, hyps)]))

    info = {"method": "supervised", "scope": scope, "epochs": epochs, "lr": lr,
            "bs": bs, "n_train": len(tr_idx), "n_val": len(val_idx),
            "n_adapted_params": int(sum(p.numel() for p in params)),
            "total_params": int(sum(p.numel() for p in model.parameters())),
            "val_cer_by_epoch": [{"epoch": 0, "val_cer": val_cer()}],
            "test_cer_by_epoch": [{"epoch": 0, "test_cer": _diag_test_cer()}]}
    best = {"epoch": 0, "val": info["val_cer_by_epoch"][0]["val_cer"],
            "state": copy.deepcopy(frozen_state)}

    idx_batches = None
    for ep in range(1, epochs + 1):
        set_train_mode()
        if arch == "crnn" and basis == "line":
            order = sorted(tr_idx, key=lambda i: train_tensors[i].shape[-1])
        else:
            order = list(tr_idx); rng.shuffle(order)
        batches = [order[s:s + bs] for s in range(0, len(order), bs)]
        for sel in tqdm(batches, desc=f"supervised[{arch}/{scope}] ep{ep}/{epochs}",
                        unit="batch", mininterval=2, leave=False):
            if arch == "crnn" and basis == "line":
                batch = M.collate_lines([train_tensors[i] for i in sel]).to(device)
                W = batch.shape[-1]
                fracs = [train_tensors[i].shape[-1] / W for i in sel]
            else:
                batch = torch.stack([train_tensors[i] for i in sel]).to(device)
                fracs = [1.0] * len(sel)
            views = [(batch, 1.0)]
            if w_aug > 0:
                views.append((augment(batch, strength=1.0), w_aug))
            sup = batch.new_zeros(())
            for view, vw in views:
                logits = model(view).float()
                if arch == "crnn":
                    s = _ctc_sup_loss(logits, fracs, [gt_ids[i] for i in sel], blank)
                else:
                    Lmax = max(1, max(len(gt_enc[i]) - 1 for i in sel))
                    tgt = torch.full((len(sel), Lmax), pad_id, dtype=torch.long,
                                     device=device)
                    for rr, i in enumerate(sel):
                        body = gt_enc[i][1:]
                        tgt[rr, :len(body)] = body
                    s = _ar_sup_loss(logits, tgt, pad_id)
                if s is not None:
                    sup = sup + vw * s
            opt.zero_grad(set_to_none=True)
            sup.backward()
            opt.step()
        vc = val_cer()
        info["val_cer_by_epoch"].append({"epoch": ep, "val_cer": vc})
        info["test_cer_by_epoch"].append({"epoch": ep, "test_cer": _diag_test_cer()})
        if vc < best["val"]:
            best = {"epoch": ep, "val": vc,
                    "state": copy.deepcopy(model.state_dict())}

    model.load_state_dict(best["state"])
    model.eval()
    info["selected_epoch"] = best["epoch"]
    info["best_val_cer"] = best["val"]
    return info


# Bottleneck-adapter training (the backbone is frozen; only the adapter trains)
def adapter_adapt(arch, model, charset, adapter, train_tensors, train_refs,
                  basis, epochs=8, lr=None, bs=None, w_aug=1.0, val_frac=0.1,
                  blank=0, seed=42):
    import copy as _copy
    device = next(model.parameters()).device
    if lr is None:
        lr = 1e-3 if arch == "crnn" else 5e-4
    if bs is None:
        bs = 8 if basis == "line" else 32
    tok = getattr(M.unwrap(model), "tokenizer", None)
    pad_id = getattr(tok, "pad_id", None) if arch != "crnn" else None

    n = len(train_tensors)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(val_frac * n)))
    val_idx, tr_idx = list(perm[:n_val]), list(perm[n_val:])
    va_t = [train_tensors[i] for i in val_idx]
    va_r = [train_refs[i] for i in val_idx]
    if arch == "crnn":
        gt_ids = [torch.tensor([charset.index(c) + 1 for c in r if c in charset],
                               dtype=torch.long) for r in train_refs]
    else:
        gt_enc = [tok.encode([r], device)[0] for r in train_refs]

    params = list(adapter.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    has_rnn = any(isinstance(m, torch.nn.RNNBase) for m in model.modules())

    def set_train_mode():
        adapter.train()
        if has_rnn:
            model.train(); set_bn_mode(model, False)
            for mod in model.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
        else:
            model.eval()

    def val_cer():
        adapter.eval()
        hyps, _ = decode_conf(arch, model, va_t, charset, basis, bs)
        return float(np.mean([ned(r, h) for r, h in zip(va_r, hyps)]))

    info = {"method": "adapter", "rank": adapter.r, "epochs": epochs, "lr": lr,
            "bs": bs, "n_train": len(tr_idx), "n_val": len(val_idx),
            "n_adapter_params": int(sum(p.numel() for p in params)),
            "total_params": int(sum(p.numel() for p in model.parameters())),
            "val_cer_by_epoch": [{"epoch": 0, "val_cer": val_cer()}]}
    best = {"epoch": 0, "val": info["val_cer_by_epoch"][0]["val_cer"],
            "state": _copy.deepcopy(adapter.state_dict())}

    for ep in range(1, epochs + 1):
        set_train_mode()
        if arch == "crnn" and basis == "line":
            order = sorted(tr_idx, key=lambda i: train_tensors[i].shape[-1])
        else:
            order = list(tr_idx); rng.shuffle(order)
        batches = [order[s:s + bs] for s in range(0, len(order), bs)]
        for sel in tqdm(batches, desc=f"adapter[{arch} r{adapter.r}] ep{ep}/{epochs}",
                        unit="batch", mininterval=2, leave=False):
            if arch == "crnn" and basis == "line":
                batch = M.collate_lines([train_tensors[i] for i in sel]).to(device)
                W = batch.shape[-1]
                fracs = [train_tensors[i].shape[-1] / W for i in sel]
            else:
                batch = torch.stack([train_tensors[i] for i in sel]).to(device)
                fracs = [1.0] * len(sel)
            views = [(batch, 1.0)]
            if w_aug > 0:
                views.append((augment(batch, strength=1.0), w_aug))
            sup = batch.new_zeros(())
            for view, vw in views:
                logits = model(view).float()
                if arch == "crnn":
                    s = _ctc_sup_loss(logits, fracs, [gt_ids[i] for i in sel], blank)
                else:
                    Lmax = max(1, max(len(gt_enc[i]) - 1 for i in sel))
                    tgt = torch.full((len(sel), Lmax), pad_id, dtype=torch.long,
                                     device=device)
                    for rr, i in enumerate(sel):
                        body = gt_enc[i][1:]
                        tgt[rr, :len(body)] = body
                    s = _ar_sup_loss(logits, tgt, pad_id)
                if s is not None:
                    sup = sup + vw * s
            opt.zero_grad(set_to_none=True)
            sup.backward()
            opt.step()
        vc = val_cer()
        info["val_cer_by_epoch"].append({"epoch": ep, "val_cer": vc})
        if vc < best["val"]:
            best = {"epoch": ep, "val": vc,
                    "state": _copy.deepcopy(adapter.state_dict())}

    adapter.load_state_dict(best["state"])
    adapter.eval()
    info["selected_epoch"] = best["epoch"]
    info["best_val_cer"] = best["val"]
    return info
