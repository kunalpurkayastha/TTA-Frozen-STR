import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from . import models as M
from .adapt import set_bn_mode


def _step_bar(steps, desc):
    return tqdm(total=steps, desc=desc, unit="step", mininterval=2, leave=False)


# Cheap feature oracle: norm-affine labeled CTC tune (lines)
def oracle_affine_tune_lines(model, lts, refs, charset, steps=60, lr=1e-3,
                             bs=8, blank=0):
    device = next(model.parameters()).device
    model.train()
    set_bn_mode(model, False)
    params = []
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            params += [mod.weight, mod.bias]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    ids_all = [torch.tensor([charset.index(c) + 1 for c in r]) for r in refs]
    batches = M.line_batches(lts, bs=bs)
    step = 0
    pbar = _step_bar(steps, "affine tune (lines)")
    while step < steps:
        for sel in batches:
            if step >= steps:
                break
            sel = [i for i in sel if len(ids_all[i]) >= 1]
            if not sel:
                continue
            batch = M.collate_lines([lts[i] for i in sel]).to(device)
            logits = model(batch).float()
            T = logits.shape[1]
            in_len = torch.tensor(
                [max(1, min(T, int(round(T * lts[i].shape[-1] / batch.shape[-1]))))
                 for i in sel], dtype=torch.long)
            logp = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            targets = torch.cat([ids_all[i] for i in sel]).to(device)
            tg_len = torch.tensor([len(ids_all[i]) for i in sel], dtype=torch.long)
            loss = F.ctc_loss(logp, targets, in_len, tg_len, blank=blank,
                              zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            pbar.update(1)
    pbar.close()
    for p in params:
        p.requires_grad_(False)
    model.eval()


def oracle_affine_tune_words(model, wts, refs, charset, steps=60, lr=1e-3,
                             bs=32, blank=0):
    device = next(model.parameters()).device
    model.train()
    set_bn_mode(model, False)
    params = []
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            params += [mod.weight, mod.bias]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    ids_all = [torch.tensor([charset.index(c) + 1 for c in r if c in charset])
               for r in refs]
    step = 0
    pbar = _step_bar(steps, "affine tune (words)")
    while step < steps:
        for s in range(0, len(wts), bs):
            if step >= steps:
                break
            sel = [i for i in range(s, min(s + bs, len(wts))) if len(ids_all[i]) >= 1]
            if not sel:
                continue
            batch = torch.stack([wts[i] for i in sel]).to(device)
            logits = model(batch).float()
            T = logits.shape[1]
            logp = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            targets = torch.cat([ids_all[i] for i in sel]).to(device)
            in_len = torch.full((len(sel),), T, dtype=torch.long)
            tg_len = torch.tensor([len(ids_all[i]) for i in sel], dtype=torch.long)
            loss = F.ctc_loss(logp, targets, in_len, tg_len, blank=blank,
                              zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            pbar.update(1)
    pbar.close()
    for p in params:
        p.requires_grad_(False)
    model.eval()


# AR cheap feature oracle: norm-affine (LN+BN) labeled tune
def norm_affine_params(scope_module):
    ps = []
    for mod in scope_module.modules():
        if isinstance(mod, (torch.nn.LayerNorm, torch.nn.modules.batchnorm._BatchNorm)):
            if mod.weight is not None:
                ps.append(mod.weight)
            if mod.bias is not None:
                ps.append(mod.bias)
    return ps


def _prep_tune(model, scope_module):
    params = norm_affine_params(scope_module)
    for p in params:
        p.requires_grad_(True)
    drop_ps = []
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            drop_ps.append((mod, mod.p))
            mod.p = 0.0
    model.eval()
    return params, drop_ps


def _end_tune(model, params, drop_ps):
    for p in params:
        p.requires_grad_(False)
    for mod, p0 in drop_ps:
        mod.p = p0
    model.eval()


def _assert_grad_live(params, tag):
    live = sum(1 for p in params if p.grad is not None and p.grad.abs().sum() > 0)
    if live == 0:
        raise RuntimeError(f"{tag}: zero grads at step 0 — silent no-op")


def tune_parseq_teacher_forced(model, crops, labels, lr, steps=60, bs=32):
    device = next(model.parameters()).device
    params, drop_ps = _prep_tune(model, model)
    opt = torch.optim.Adam(params, lr=lr)
    tok = model.tokenizer
    inner = model.model  # hub system wraps the real module as .model
    step = 0
    pbar = _step_bar(steps, "parseq TF tune")
    while step < steps:
        for s in range(0, len(crops), bs):
            if step >= steps:
                break
            batch = torch.stack(crops[s: s + bs]).to(device)
            ids = tok.encode(labels[s: s + bs], device)  # (B, L) [BOS ... EOS pad]
            tgt_in, tgt_out = ids[:, :-1], ids[:, 1:]
            memory = inner.encode(batch)
            L = tgt_in.shape[1]
            mask = torch.triu(torch.full((L, L), float("-inf"), device=device), 1)
            te = inner.decode(tgt_in, memory, tgt_query_mask=mask)
            logits = inner.head(te)
            loss = F.cross_entropy(
                logits.flatten(0, 1), tgt_out.flatten(),
                ignore_index=tok.pad_id if hasattr(tok, "pad_id") else 96)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                _assert_grad_live(params, "parseq teacher-forced tune")
            opt.step()
            step += 1
            pbar.update(1)
    pbar.close()
    _end_tune(model, params, drop_ps)


def tune_abinet_vision(model, crops, labels, lr, steps=60, bs=32):
    device = next(model.parameters()).device
    vision = model.model.vision if hasattr(model, "model") else model.vision
    params, drop_ps = _prep_tune(model, vision)
    opt = torch.optim.Adam(params, lr=lr)
    tok = model.tokenizer
    step = 0
    pbar = _step_bar(steps, "abinet vision tune")
    while step < steps:
        for s in range(0, len(crops), bs):
            if step >= steps:
                break
            batch = torch.stack(crops[s: s + bs]).to(device)
            ids = tok.encode(labels[s: s + bs], device)
            tgt = ids[:, 1:]  # drop BOS: vision logits predict [y1..yn, EOS, ...]
            res = vision(batch)
            logits = res["logits"] if isinstance(res, dict) else res
            L = min(logits.shape[1], tgt.shape[1])
            loss = F.cross_entropy(
                logits[:, :L].flatten(0, 1), tgt[:, :L].flatten(),
                ignore_index=tok.pad_id if hasattr(tok, "pad_id") else 96)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                _assert_grad_live(params, "abinet vision-CE tune")
            opt.step()
            step += 1
            pbar.update(1)
    pbar.close()
    _end_tune(model, params, drop_ps)


# Strong frontier: last-block / full CTC fine-tune (CRNN)
def params_for_scope(model, scope):
    if scope == "full":
        return [p for p in model.parameters()]
    # last_block: BiLSTM + classifier + the deepest conv group
    named = list(model.named_parameters())
    rnn_like = [p for n, p in named if any(
        k in n.lower() for k in ("rnn", "lstm", "linear", "fc", "head", "classifier"))]
    if rnn_like:
        convs = [(n, p) for n, p in named if "conv" in n.lower() or "cnn" in n.lower()]
        tail = [p for _, p in convs[-4:]]
        return rnn_like + tail
    return [p for _, p in named[len(named) // 2:]]  # fallback: last half


def ctc_tune_scope(model, lts, refs, charset, params, lr, steps, bs=8, blank=0):
    device = next(model.parameters()).device
    model.train()
    set_bn_mode(model, False)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam([p for p in params], lr=lr)
    ids_all = [torch.tensor([charset.index(c) + 1 for c in r]) for r in refs]
    batches = M.line_batches(lts, bs=bs)
    step = 0
    pbar = _step_bar(steps, "scope FT")
    while step < steps:
        for sel in batches:
            if step >= steps:
                break
            sel = [i for i in sel if len(ids_all[i]) >= 1]
            if not sel:
                continue
            batch = M.collate_lines([lts[i] for i in sel]).to(device)
            logits = model(batch).float()
            T = logits.shape[1]
            in_len = torch.tensor(
                [max(1, min(T, int(round(T * lts[i].shape[-1] / batch.shape[-1]))))
                 for i in sel], dtype=torch.long)
            logp = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            targets = torch.cat([ids_all[i] for i in sel]).to(device)
            tg_len = torch.tensor([len(ids_all[i]) for i in sel], dtype=torch.long)
            loss = F.ctc_loss(logp, targets, in_len, tg_len, blank=blank,
                              zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                live = sum(1 for p in params
                           if p.grad is not None and p.grad.abs().sum() > 0)
                if live == 0:
                    raise RuntimeError("scope tune: zero grads — silent no-op")
            opt.step()
            step += 1
            pbar.update(1)
    pbar.close()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
