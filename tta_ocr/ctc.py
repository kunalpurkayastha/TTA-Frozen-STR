import numpy as np
import torch
import torch.nn.functional as F

from .lm import CharLM


def greedy_ctc_decode(probs_t: torch.Tensor, charset: str, blank: int = 0) -> str:
    ids = probs_t.argmax(-1).tolist()
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank:
            j = i - 1 if blank == 0 else i
            if 0 <= j < len(charset):
                out.append(charset[j])
        prev = i
    return "".join(out)


def ctc_beam_lm(probs_t: np.ndarray, charset: str, lm: "CharLM | None",
                beam=12, alpha=0.6, beta=0.6, blank=0) -> str:
    from collections import defaultdict
    T, C = probs_t.shape
    logp = np.log(probs_t + 1e-12)
    beams = {"": (0.0, -np.inf, 0.0)}  # prefix -> (logp_blank, logp_nonblank, lm_score)
    for t in range(T):
        nxt = defaultdict(lambda: (-np.inf, -np.inf, 0.0))
        # top-16 chars per frame so the LM can rescue chars ranked low acoustically
        top = np.argsort(logp[t])[-16:]
        for pre, (pb, pnb, lms) in beams.items():
            p_tot = np.logaddexp(pb, pnb)
            b_pb, b_pnb, _ = nxt[pre]
            nxt[pre] = (np.logaddexp(b_pb, p_tot + logp[t, blank]), b_pnb, lms)
            for ci in top:
                if ci == blank:
                    continue
                ch = charset[ci - 1] if blank == 0 else charset[ci]
                np_pre = pre + ch
                # the LM corpus is lowercase-normalized; score case-folded
                add_lm = (alpha * lm.logp_next(pre.lower(), ch.lower()) + beta
                          if lm else 0.0)
                if pre and ch == pre[-1]:
                    e_pb, e_pnb, e_lms = nxt[np_pre]
                    nxt[np_pre] = (e_pb, np.logaddexp(e_pnb, pb + logp[t, ci]), lms + add_lm)
                    s_pb, s_pnb, _ = nxt[pre]
                    nxt[pre] = (s_pb, np.logaddexp(s_pnb, pnb + logp[t, ci]), lms)
                else:
                    e_pb, e_pnb, e_lms = nxt[np_pre]
                    nxt[np_pre] = (e_pb, np.logaddexp(e_pnb, p_tot + logp[t, ci]), lms + add_lm)
        scored = sorted(nxt.items(), key=lambda kv: -(np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2]))
        beams = dict(scored[:beam])
    best = max(beams.items(),
               key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2]
               + (alpha * lm.logp_end(kv[0].lower()) if lm else 0.0))
    return best[0]


def nbest_labels(probs_np: np.ndarray, charset: str, k: int, beam: int = 12,
                 blank: int = 0):
    from collections import defaultdict
    T, C = probs_np.shape
    logp = np.log(probs_np + 1e-12)
    beams = {"": (0.0, -np.inf)}
    for t in range(T):
        nxt = defaultdict(lambda: (-np.inf, -np.inf))
        top = np.argsort(logp[t])[-16:]
        for pre, (pb, pnb) in beams.items():
            p_tot = np.logaddexp(pb, pnb)
            b_pb, b_pnb = nxt[pre]
            nxt[pre] = (np.logaddexp(b_pb, p_tot + logp[t, blank]), b_pnb)
            for ci in top:
                if ci == blank:
                    continue
                ch = charset[ci - 1] if blank == 0 else charset[ci]
                np_pre = pre + ch
                if pre and ch == pre[-1]:
                    e_pb, e_pnb = nxt[np_pre]
                    nxt[np_pre] = (e_pb, np.logaddexp(e_pnb, pb + logp[t, ci]))
                    s_pb, s_pnb = nxt[pre]
                    nxt[pre] = (s_pb, np.logaddexp(s_pnb, pnb + logp[t, ci]))
                else:
                    e_pb, e_pnb = nxt[np_pre]
                    nxt[np_pre] = (e_pb, np.logaddexp(e_pnb, p_tot + logp[t, ci]))
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    ranked = sorted(beams.items(), key=lambda kv: -np.logaddexp(*kv[1]))
    return [lab for lab, _ in ranked if lab][:k]


def ctc_loglik(logp_tc: torch.Tensor, label: str, charset: str, blank: int = 0):
    ids = torch.tensor([charset.index(c) + 1 for c in label if c in charset],
                       device=logp_tc.device)
    if len(ids) == 0:
        return None
    T = logp_tc.shape[0]
    if len(ids) > T:
        return None
    ll = -F.ctc_loss(logp_tc.unsqueeze(1), ids.unsqueeze(0),
                     torch.tensor([T]), torch.tensor([len(ids)]),
                     blank=blank, reduction="sum", zero_infinity=True)
    return ll


def per_frame_entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(-1).mean()


def blank_stats(logits: torch.Tensor, blank: int = 0):
    p = F.softmax(logits, dim=-1)
    blank_mass = float(p[..., blank].mean())
    blank_frame_rate = float((p.argmax(-1) == blank).float().mean())
    return blank_mass, blank_frame_rate


def fb_marginal_entropy_ref(logits: torch.Tensor, charset: str, blank: int = 0,
                            max_label_len: int = 80) -> torch.Tensor:
    B = logits.shape[0]
    logp_all = F.log_softmax(logits, dim=-1)
    losses = []
    for b in range(B):
        logp = logp_all[b]                       # (T, C) with grad
        probs = logp.exp()
        with torch.no_grad():
            y = greedy_ctc_decode(probs.detach().cpu(), charset, blank)
        if not (1 <= len(y) <= max_label_len):
            continue
        ids = torch.tensor([charset.index(c) + 1 for c in y], device=logits.device)
        L, T = len(y), logp.shape[0]
        S = 2 * L + 1
        ext = torch.full((S,), blank, dtype=torch.long, device=logits.device)
        ext[1::2] = ids
        em = logp[:, ext]                        # (T, S) emission log-probs
        neg = torch.tensor(-1e10, device=logits.device)
        alpha = torch.full((T, S), -1e10, device=logits.device)
        alpha[0, 0] = em[0, 0]
        if S > 1:
            alpha[0, 1] = em[0, 1]
        for t in range(1, T):
            stay = alpha[t - 1]
            prev1 = torch.cat([neg.view(1), alpha[t - 1, :-1]])
            prev2 = torch.cat([neg.view(1), neg.view(1), alpha[t - 1, :-2]])
            skip_ok = torch.zeros(S, dtype=torch.bool, device=logits.device)
            if L > 1:
                for s in range(3, S, 2):
                    if ext[s] != ext[s - 2]:
                        skip_ok[s] = True
            prev2 = torch.where(skip_ok, prev2, torch.full_like(prev2, -1e10))
            alpha[t] = em[t] + torch.logsumexp(torch.stack([stay, prev1, prev2]), dim=0)
        betav = torch.full((T, S), -1e10, device=logits.device)
        betav[T - 1, S - 1] = 0.0
        if S > 1:
            betav[T - 1, S - 2] = 0.0
        for t in range(T - 2, -1, -1):
            stay = betav[t + 1] + em[t + 1]
            nxt1 = torch.cat([betav[t + 1, 1:] + em[t + 1, 1:], neg.view(1)])
            nxt2_vals = torch.cat([betav[t + 1, 2:] + em[t + 1, 2:], neg.view(1), neg.view(1)])
            skip_ok = torch.zeros(S, dtype=torch.bool, device=logits.device)
            for s in range(1, S - 2, 2):
                if ext[s] != ext[s + 2]:
                    skip_ok[s] = True
            nxt2 = torch.where(skip_ok, nxt2_vals, torch.full_like(nxt2_vals, -1e10))
            betav[t] = torch.logsumexp(torch.stack([stay, nxt1, nxt2]), dim=0)
        logZ = torch.logsumexp(alpha[T - 1, S - 2:], dim=0)
        gamma = alpha + betav - logZ                  # (T, S) log occupancy
        g_char = gamma[:, 1::2]                       # (T, L)
        r = torch.softmax(g_char, dim=1)              # positions per frame
        w_t = g_char.exp().sum(1).clamp(0, 1)         # frame in-char mass
        p = probs
        nb = (1.0 - p[:, blank]).clamp_min(1e-6)
        q = p[:, 1:] / nb.unsqueeze(1)                # (T, C-1) char distribution
        m = torch.einsum("tl,tc->lc", r * w_t.unsqueeze(1), q)  # (L, C-1)
        m = m / m.sum(1, keepdim=True).clamp_min(1e-9)
        h = -(m * (m + 1e-9).log()).sum(1).mean()
        losses.append(h)
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def fb_marginal_entropy(logits: torch.Tensor, charset: str, blank: int = 0,
                        max_label_len: int = 80) -> torch.Tensor:
    B, T, C = logits.shape
    device = logits.device
    NEG = -1e10
    logp_all = F.log_softmax(logits, dim=-1)
    # greedy pseudo-labels (detached); keep items with a sane label length
    ys, keep = [], []
    with torch.no_grad():
        pr = logp_all.exp()
        for b in range(B):
            y = greedy_ctc_decode(pr[b].detach().cpu(), charset, blank)
            if 1 <= len(y) <= max_label_len:
                ys.append(y)
                keep.append(b)
    if not ys:
        return logits.sum() * 0.0
    n = len(ys)
    logp = logp_all[keep]                                   # (n, T, C) w/ grad
    Ls = torch.tensor([len(y) for y in ys], device=device)
    L_max = int(Ls.max())
    S_max = 2 * L_max + 1
    Ss = 2 * Ls + 1                                          # (n,)
    ext = torch.full((n, S_max), blank, dtype=torch.long, device=device)
    for j, y in enumerate(ys):
        ext[j, 1:2 * len(y):2] = torch.tensor(
            [charset.index(c) + 1 for c in y], device=device)
    sidx = torch.arange(S_max, device=device)
    state_valid = sidx.unsqueeze(0) < Ss.unsqueeze(1)        # (n, S)
    # emissions for every lattice state, invalid states neutralized
    em = torch.gather(logp, 2, ext.unsqueeze(1).expand(n, T, S_max))
    em = em.masked_fill(~state_valid.unsqueeze(1), NEG)      # (n, T, S)
    skip_a = torch.zeros(n, S_max, dtype=torch.bool, device=device)
    if S_max >= 4:
        skip_a[:, 3::2] = ext[:, 3::2] != ext[:, 1:S_max - 2:2]
    skip_a &= state_valid
    # backward: from odd s with s+2 <= S_b-1 when ext[s] != ext[s+2]
    skip_b = torch.zeros(n, S_max, dtype=torch.bool, device=device)
    if S_max >= 4:
        skip_b[:, 1:S_max - 2:2] = ext[:, 1:S_max - 2:2] != ext[:, 3::2]
    skip_b &= (sidx.unsqueeze(0) + 2) < Ss.unsqueeze(1)
    negcol = torch.full((n, 1), NEG, device=device)
    neg_like = torch.full((n, S_max), NEG, device=device)
    # forward pass
    alphas = []
    a = torch.full((n, S_max), NEG, device=device)
    a = a.clone()
    a[:, 0] = em[:, 0, 0]
    a[:, 1] = em[:, 0, 1]                                    # S >= 3 always
    alphas.append(a)
    for t in range(1, T):
        prev1 = torch.cat([negcol, a[:, :-1]], dim=1)
        prev2 = torch.cat([negcol, negcol, a[:, :-2]], dim=1)
        prev2 = torch.where(skip_a, prev2, neg_like)
        a = em[:, t] + torch.logsumexp(torch.stack([a, prev1, prev2]), dim=0)
        a = a.masked_fill(~state_valid, NEG)
        alphas.append(a)
    alpha = torch.stack(alphas, dim=1)                       # (n, T, S)
    # backward pass
    betas = [None] * T
    bb = torch.full((n, S_max), NEG, device=device)
    bb = bb.scatter(1, (Ss - 1).unsqueeze(1), 0.0)
    bb = bb.scatter(1, (Ss - 2).unsqueeze(1), 0.0)
    betas[T - 1] = bb
    for t in range(T - 2, -1, -1):
        be = bb + em[:, t + 1]
        nxt1 = torch.cat([be[:, 1:], negcol], dim=1)
        nxt2 = torch.cat([be[:, 2:], negcol, negcol], dim=1)
        nxt2 = torch.where(skip_b, nxt2, neg_like)
        bb = torch.logsumexp(torch.stack([be, nxt1, nxt2]), dim=0)
        bb = bb.masked_fill(~state_valid, NEG)
        betas[t] = bb
    beta = torch.stack(betas, dim=1)                         # (n, T, S)
    # normalizer per item: LSE of final alpha at states S_b-1, S_b-2
    a_fin = alpha[:, T - 1]
    logZ = torch.logaddexp(a_fin.gather(1, (Ss - 1).unsqueeze(1)),
                           a_fin.gather(1, (Ss - 2).unsqueeze(1))).squeeze(1)
    gamma = alpha + beta - logZ.view(n, 1, 1)                # (n, T, S)
    g_char = gamma[:, :, 1::2][:, :, :L_max]                 # (n, T, L_max)
    pos_valid = torch.arange(L_max, device=device).unsqueeze(0) < Ls.unsqueeze(1)
    g_char = g_char.masked_fill(~pos_valid.unsqueeze(1), NEG)
    r = torch.softmax(g_char, dim=2)                         # positions/frame
    w_t = g_char.exp().sum(2).clamp(0, 1)                    # (n, T)
    p = logp.exp()
    nb = (1.0 - p[:, :, blank]).clamp_min(1e-6)
    q = p[:, :, 1:] / nb.unsqueeze(2)                        # (n, T, C-1)
    m = torch.einsum("ntl,ntc->nlc", r * w_t.unsqueeze(2), q)
    m = m / m.sum(2, keepdim=True).clamp_min(1e-9)
    h = -(m * (m + 1e-9).log()).sum(2)                       # (n, L_max)
    per_item = (h * pos_valid).sum(1) / Ls                   # mean over valid L
    return per_item.mean()
