import _setup  # noqa: F401
import argparse
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from tta_ocr import paths
from tta_ocr import data as D
from tta_ocr import models as M
from tta_ocr import selftrain as ST
from tta_ocr import adapter as AD
from tta_ocr.adapt import eval_decode_episode
from tta_ocr.text import strip_spaces, normalize_text, cer, metric_suite

ADAPTERS = paths.WEIGHTS / "adapters"


def decode(model, arch, basis, ts, charset):
    model.eval()
    if arch == "crnn":
        if basis == "line":
            return eval_decode_episode(model, ts, charset)
        with torch.no_grad():
            lg = M.crnn_logits_words(model, ts)
        return [strip_spaces(normalize_text(h)) for h in M.greedy_decode_ctc(list(lg), charset)]
    return [strip_spaces(normalize_text(h)) for h in M.ar_decode(model, torch.stack(ts))]


def boot(refs, before, after):
    pb = np.array([cer(r, h) for r, h in zip(refs, before)])
    pa = np.array([cer(r, h) for r, h in zip(refs, after)])
    d = pa - pb
    rng = np.random.default_rng(0)
    bt = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    p = float(min(1.0, 2 * min((bt >= 0).mean(), (bt <= 0).mean())))
    return pb, pa, {"point": float(d.mean()), "ci_lo": float(np.percentile(bt, 2.5)),
                    "ci_hi": float(np.percentile(bt, 97.5)), "p_boot": p}


def save_run(name, base, refs, before, after, extra):
    mb, ma = metric_suite(refs, before), metric_suite(refs, after)
    pb, pa, dcer = boot(refs, before, after)
    out = dict(base)
    out.update({"before": mb, "after": ma, "delta_cer": dcer,
                "delta_char_acc": float(ma["char_accuracy"] - mb["char_accuracy"]),
                "delta_one_minus_ned": float(ma["one_minus_ned"] - mb["one_minus_ned"]),
                "delta_accuracy": float(ma["accuracy"] - mb["accuracy"]),
                "improved_frac": float((pa < pb).mean()), "regressed_frac": float((pa > pb).mean()),
                "per_item": {"cer_before": [float(x) for x in pb], "cer_after": [float(x) for x in pa]},
                "hyps": {"before": before, "after": after, "refs": refs}})
    out.update(extra)
    paths.save_json(name, out)
    print(f"[{base['domain']}/{base['arch']}] CER {mb['cer']*100:.2f}->{ma['cer']*100:.2f} "
          f"dCER {dcer['point']*100:+.2f} p={dcer['p_boot']:.3f}", flush=True)


def tensors(domain, basis, split, limit):
    items = D.load_domain_split(domain, split=split, limit=limit or None)
    fn = M.line_tensor if basis == "line" else M.word_tensor
    return [fn(im) for im, _ in items], [strip_spaces(t) for _, t in items]


# --- input-adaptation operators -------------------------------------------
def _gray_world(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    m = a.reshape(-1, 3).mean(0) + 1e-6
    return Image.fromarray(np.clip(a * (m.mean() / m), 0, 255).astype(np.uint8))


def _stretch(im):
    return ImageOps.autocontrast(im.convert("RGB"), cutoff=2)


def _white_patch(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    p = np.percentile(a.reshape(-1, 3), 99, axis=0) + 1e-6
    return Image.fromarray(np.clip(a * (255.0 / p), 0, 255).astype(np.uint8))


OPERATORS = [("identity", lambda im: im), ("stretch", _stretch),
             ("white_patch", _white_patch), ("gw_stretch", lambda im: _stretch(_gray_world(im)))]


def _view(model, arch, pil, fn, charset, bs):
    ts = [M.word_tensor(fn(im)) for im in pil]
    if arch == "crnn":
        with torch.no_grad():
            pr = torch.softmax(M.crnn_logits_words(model, ts, bs=bs), dim=-1)
        hyp = [strip_spaces(normalize_text(h)) for h in M.greedy_decode_ctc(list(pr), charset)]
        am, top = pr.argmax(-1), pr.max(-1).values
        mask = (am != 0).float()
        conf = ((top * mask).sum(-1) / mask.sum(-1).clamp(min=1)).numpy()
        return hyp, conf, pr
    tok = M.unwrap(model).tokenizer
    dev = next(model.parameters()).device
    hyp, conf, probs = [], [], []
    with torch.no_grad():
        for i in range(0, len(ts), bs):
            p = model(torch.stack(ts[i:i + bs]).to(dev)).softmax(-1).float().cpu()
            labels, _ = tok.decode(p)
            for j, lab in enumerate(labels):
                hyp.append(strip_spaces(normalize_text(lab)))
                t = p[j].max(-1).values
                conf.append(float(t[:max(1, min(len(lab) + 1, len(t)))].mean()))
            probs.append(p)
    return hyp, np.array(conf), torch.cat(probs)


def _decode_probs(model, arch, probs, charset):
    if arch == "crnn":
        return [strip_spaces(normalize_text(h)) for h in M.greedy_decode_ctc(list(probs), charset)]
    labels, _ = M.unwrap(model).tokenizer.decode(probs)
    return [strip_spaces(normalize_text(h)) for h in labels]


# --- the four adaptation modes --------------------------------------------
def run_selftrain(a):
    basis = D.DOMAINS[a.domain][1]
    if a.arch != "crnn" and basis == "line":
        raise SystemExit(f"{a.arch} runs on word domains only")
    ts, refs = tensors(a.domain, basis, "test", a.limit)
    model, charset = M.load_model(a.arch, paths.get_device(a.device))
    before = decode(model, a.arch, basis, ts, charset)
    after, info = ST.self_train_adapt(a.arch, model, charset, ts, basis, scope=a.scope,
                                      epochs=a.epochs, lr=a.lr, bs=a.bs, seed=a.seed)
    save_run(f"adaptation_{a.domain}_{a.arch}",
             {"domain": a.domain, "arch": a.arch, "basis": basis, "method": "selftrain",
              "n_test": len(ts)}, refs, before, after,
             {"n_adapted_params": info["n_adapted_params"],
              "total_params": int(sum(p.numel() for p in model.parameters())), "adapt_info": info})


def run_supervised(a):
    basis = D.DOMAINS[a.domain][1]
    if a.arch != "crnn" and basis == "line":
        raise SystemExit(f"{a.arch} runs on word domains only")
    te_ts, te_refs = tensors(a.domain, basis, "test", a.limit)
    tr_ts, tr_refs = tensors(a.domain, basis, "train", a.train_limit)
    model, charset = M.load_model(a.arch, paths.get_device(a.device))
    before = decode(model, a.arch, basis, te_ts, charset)
    info = ST.supervised_adapt(a.arch, model, charset, tr_ts, tr_refs, basis,
                               scope=a.scope, epochs=a.epochs, lr=a.lr, bs=a.bs,
                               w_aug=a.w_aug, val_frac=a.val_frac, seed=a.seed)
    after = decode(model, a.arch, basis, te_ts, charset)
    tag = a.tag or a.scope
    save_run(f"supervised_{a.domain}_{a.arch}_{tag}",
             {"domain": a.domain, "arch": a.arch, "basis": basis, "method": "supervised",
              "scope": a.scope, "n_test": len(te_ts)}, te_refs, before, after,
             {"n_adapted_params": info["n_adapted_params"], "total_params": info["total_params"],
              "adapt_info": info, "tag": tag})


def run_input(a):
    basis = D.DOMAINS[a.domain][1]
    if basis != "word":
        raise SystemExit("input adaptation is for word-crop domains")
    te = D.load_domain_split(a.domain, split="test", limit=a.limit or None)
    pil = [im.convert("RGB") for im, _ in te]
    refs = [strip_spaces(t) for _, t in te]
    model, charset = M.load_model(a.arch, paths.get_device(a.device))
    model.eval()
    H, C, P = [], [], []
    for _, fn in OPERATORS:
        h, c, p = _view(model, a.arch, pil, fn, charset, a.bs or 256)
        H.append(h); C.append(c); P.append(p)
    before = H[0]
    info = {"operators": [o[0] for o in OPERATORS]}
    if a.mode == "conf":
        pick = np.stack(C).argmax(0)
        after = [H[pick[i]][i] for i in range(len(pil))]
        info["selector"] = "per-image max confidence (label-free)"
    elif a.mode == "mean":
        after = _decode_probs(model, a.arch, sum(P) / len(P), charset)
        info["selector"] = "mean softmax over operators"
    else:
        tr = D.load_domain_split(a.domain, split="train", limit=a.train_limit)
        vp = [im.convert("RGB") for im, _ in tr]
        vr = [strip_spaces(t) for _, t in tr]
        rng = np.random.default_rng(a.seed)
        idx = rng.permutation(len(vp))[:max(1, int(round(a.val_frac * len(vp))))]
        vp, vr = [vp[i] for i in idx], [vr[i] for i in idx]
        vc = [metric_suite(vr, _view(model, a.arch, vp, fn, charset, a.bs or 256)[0])["cer"]
              for _, fn in OPERATORS]
        best = int(np.argmin(vc))
        after = H[best]
        info["selected_operator"] = OPERATORS[best][0]
        info["val_cer_by_operator"] = {OPERATORS[k][0]: float(vc[k]) for k in range(len(OPERATORS))}
    tag = a.tag or a.mode
    save_run(f"input_{a.domain}_{a.arch}_{tag}",
             {"domain": a.domain, "arch": a.arch, "basis": basis, "method": "input_adapt",
              "mode": a.mode, "n_test": len(pil)}, refs, before, after, {"adapt_info": info})


def run_adapter(a):
    train_doms = [d for d in a.train.split(",") if d]
    test_doms = [d for d in (a.test.split(",") if a.test else a.train.split(",")) if d]
    if not test_doms:
        raise SystemExit("pass --test or --train")
    bases = {D.DOMAINS[d][1] for d in train_doms + test_doms}
    if len(bases) > 1:
        raise SystemExit(f"mixed bases {bases}; keep line and word domains separate")
    basis = bases.pop()
    if a.arch != "crnn" and basis == "line":
        raise SystemExit(f"{a.arch} runs on word domains only")
    tag = a.tag or ("_".join(train_doms) + f"_{a.arch}_r{a.r}" if train_doms else f"loaded_{a.arch}")
    device = paths.get_device(a.device)
    model, charset = M.load_model(a.arch, device)
    n_classes = model(torch.zeros(1, 3, 32, 128, device=device)).shape[-1]
    test_data = {d: tensors(d, basis, "test", a.test_limit) for d in test_doms}
    before = {d: decode(model, a.arch, basis, ts, charset) for d, (ts, _) in test_data.items()}

    source = train_doms
    if a.load:
        loaded, lmeta = AD.load_adapter(a.load, device)
        adapter, handle, ainfo = AD.attach_adapter(model, r=loaded.r, n_classes=n_classes, adapter=loaded)
        AD.freeze_backbone_train_adapter(model, adapter)
        source = lmeta.get("train_domains", [])
        train_info = {"loaded_from": a.load, "source_domains": source}
    else:
        adapter, handle, ainfo = AD.attach_adapter(model, r=a.r, n_classes=n_classes)
        AD.freeze_backbone_train_adapter(model, adapter)
        tr_ts, tr_refs = [], []
        for d in train_doms:
            ts, rs = tensors(d, basis, "train", a.train_limit)
            tr_ts += ts; tr_refs += rs
        train_info = ST.adapter_adapt(a.arch, model, charset, adapter, tr_ts, tr_refs, basis,
                                      epochs=a.epochs, lr=a.lr, bs=a.bs, w_aug=a.w_aug,
                                      val_frac=a.val_frac, seed=a.seed)
        ADAPTERS.mkdir(parents=True, exist_ok=True)
        AD.save_adapter(adapter, ADAPTERS / f"{tag}.pt",
                        meta={"arch": a.arch, "train_domains": train_doms, "r": a.r, "basis": basis})

    adapter.eval()
    per_test = {}
    for d, (ts, refs) in test_data.items():
        after = decode(model, a.arch, basis, ts, charset)
        mb, ma = metric_suite(refs, before[d]), metric_suite(refs, after)
        _, _, dl = boot(refs, before[d], after)
        per_test[d] = {"n_test": len(ts), "before": mb, "after": ma, "delta_cer": dl,
                       "delta_char_acc": ma["char_accuracy"] - mb["char_accuracy"],
                       "delta_accuracy": ma["accuracy"] - mb["accuracy"],
                       "hyps": {"before": before[d], "after": after, "refs": refs}}
        print(f"[adapter:{tag}] {d}: CER {mb['cer']*100:.2f}->{ma['cer']*100:.2f} "
              f"({dl['point']*100:+.2f}, p={dl['p_boot']:.3f})", flush=True)
    handle.remove()
    paths.save_json(f"adapter_{tag}",
                    {"tag": tag, "arch": a.arch, "basis": basis, "rank": a.r,
                     "train_domains": train_doms, "source_domains": source, "test_domains": test_doms,
                     "n_adapter_params": ainfo["n_adapter_params"],
                     "total_params": int(sum(p.numel() for p in model.parameters())),
                     "classifier": ainfo["classifier"], "feature_dim": ainfo["feature_dim"],
                     "adapt_info": train_info, "per_test": per_test})


def main():
    ap = argparse.ArgumentParser(description="Test-time adaptation of frozen scene-text recognizers")
    sub = ap.add_subparsers(dest="method", required=True)

    def common(p):
        p.add_argument("--arch", default="crnn", choices=M.ARCHS)
        p.add_argument("--lr", type=float, default=None)
        p.add_argument("--bs", type=int, default=None)
        p.add_argument("--device", default="auto")
        p.add_argument("--seed", type=int, default=42)

    s = sub.add_parser("selftrain", help="label-free source-free self-training")
    common(s); s.add_argument("--domain", required=True, choices=list(D.DOMAINS))
    s.add_argument("--scope", default=None); s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("supervised", help="GT-supervised parameter-efficient adaptation")
    common(s); s.add_argument("--domain", required=True, choices=list(D.DOMAINS))
    s.add_argument("--scope", default="decoder", help="norm | decoder | full")
    s.add_argument("--epochs", type=int, default=8); s.add_argument("--w-aug", type=float, default=1.0)
    s.add_argument("--val-frac", type=float, default=0.1); s.add_argument("--train-limit", type=int, default=3000)
    s.add_argument("--limit", type=int, default=0); s.add_argument("--tag", default=None)

    s = sub.add_parser("input", help="non-destructive test-time input adaptation")
    common(s); s.add_argument("--domain", required=True, choices=list(D.DOMAINS))
    s.add_argument("--mode", default="conf", choices=("conf", "val", "mean"))
    s.add_argument("--val-frac", type=float, default=0.1); s.add_argument("--train-limit", type=int, default=3000)
    s.add_argument("--limit", type=int, default=0); s.add_argument("--tag", default=None)

    s = sub.add_parser("adapter", help="architecture-agnostic bottleneck adapter")
    common(s); s.add_argument("--train", default=""); s.add_argument("--test", default="")
    s.add_argument("--load", default=""); s.add_argument("--r", type=int, default=64)
    s.add_argument("--epochs", type=int, default=8); s.add_argument("--w-aug", type=float, default=1.0)
    s.add_argument("--val-frac", type=float, default=0.1); s.add_argument("--train-limit", type=int, default=3000)
    s.add_argument("--test-limit", type=int, default=0); s.add_argument("--tag", default=None)

    a = ap.parse_args()
    paths.set_seed(a.seed)
    {"selftrain": run_selftrain, "supervised": run_supervised,
     "input": run_input, "adapter": run_adapter}[a.method](a)


if __name__ == "__main__":
    main()
