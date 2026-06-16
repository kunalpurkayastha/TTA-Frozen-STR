import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from . import paths

ARCHS = ("crnn", "parseq", "abinet")
CHECKPOINTS = paths.WEIGHTS / "checkpoints"
STRHUB_REPO = paths.WEIGHTS / "strhub_repo"
# official weight files from github.com/baudm/parseq releases (v1.0.0)
WEIGHT_FILES = {
    "crnn": "crnn-679d0e31.pt",
    "parseq": "parseq-bb5792a6.pt",
    "abinet": "abinet-1d1e373e.pt",
}
# DATR lives outside the package (cloned reference repo); override with env var
DATR_ROOT = Path(os.environ.get(
    "DATR_ROOT", str(paths.ROOT.parent / "external" / "DATR")))


def _import_strhub(root: Path):
    root = str(root)
    for k in [k for k in sys.modules if k == "strhub" or k.startswith("strhub.")]:
        del sys.modules[k]
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    import strhub  # noqa: F401
    return sys.modules["strhub"]


def load_model(name: str, device=None):
    device = device or paths.get_device()
    ckpt = CHECKPOINTS / WEIGHT_FILES[name]
    if not ckpt.exists():
        raise FileNotFoundError(
            f"{ckpt} missing — run scripts/download_weights.py")
    if not (STRHUB_REPO / "strhub").exists():
        raise FileNotFoundError(
            f"{STRHUB_REPO} missing — run scripts/download_weights.py")
    _import_strhub(STRHUB_REPO)
    from strhub.models.utils import create_model  # noqa: E402
    m = create_model(name, pretrained=False)
    sd = torch.load(ckpt, map_location="cpu")
    target = m.model if "parseq" in name else m
    target.load_state_dict(sd)
    m = m.eval().to(device)
    tok = m.tokenizer
    if name == "crnn":
        charset = "".join(tok._itos[1:])  # skip blank; the 94 train chars
    else:
        # AR _itos = [E] + charset + [B] + [P]; specials are multi-char tokens
        charset = "".join(t for t in tok._itos if len(t) == 1)
    return m, charset


def load_datr(ckpt_path: str, device=None, charset_test="0123456789abcdefghijklmnopqrstuvwxyz"):
    device = device or paths.get_device()
    if not DATR_ROOT.exists():
        raise FileNotFoundError(
            f"DATR repo not found at {DATR_ROOT} — clone "
            f"https://github.com/kunalpurkayastha/DATR there or set DATR_ROOT")
    # DATR targets pytorch-lightning 1.x; shim the type aliases PL 2 removed
    import typing
    import pytorch_lightning.utilities.types as plt_types
    for name, alias in (("EPOCH_OUTPUT", typing.List[typing.Any]),
                        ("STEP_OUTPUT", typing.Any)):
        if not hasattr(plt_types, name):
            setattr(plt_types, name, alias)
    for k in [k for k in sys.modules if k == "clip" or k.startswith("clip.")]:
        del sys.modules[k]
    _import_strhub(DATR_ROOT)
    # keep CLIP backbone downloads inside the repo (default is ~/.cache/clip)
    import clip as datr_clip  # DATR's vendored clip package
    _orig_clip_load = datr_clip.load

    def _clip_load(name, device="cpu", jit=False, download_root=None):
        return _orig_clip_load(name, device=device, jit=jit,
                               download_root=download_root
                               or str(paths.WEIGHTS / "clip"))
    datr_clip.load = _clip_load
    from strhub.models.utils import load_from_checkpoint  # noqa: E402
    m = load_from_checkpoint(str(ckpt_path), charset_test=charset_test,
                             map_location=str(device))
    return m.eval().to(device), charset_test


# Image tensors
def word_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize((128, 32), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - 0.5) / 0.5


def line_tensor(img: Image.Image, max_w: int = 1024) -> torch.Tensor:
    w, h = img.size
    new_w = max(32, min(max_w, int(round(w * 32 / h))))
    img = img.convert("RGB").resize((new_w, 32), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - 0.5) / 0.5


def collate_lines(tensors):
    W = max(t.shape[-1] for t in tensors)
    out = torch.full((len(tensors), 3, 32, W), 1.0)  # white bg in normalized space
    for i, t in enumerate(tensors):
        out[i, :, :, : t.shape[-1]] = t
    return out


def line_batches(tensors, bs=8):
    idx = sorted(range(len(tensors)), key=lambda i: tensors[i].shape[-1])
    return [idx[s: s + bs] for s in range(0, len(idx), bs)]


# Forwards / decodes
@torch.no_grad()
def crnn_logits_lines(model, line_tensors, bs=8, device=None):
    device = device or next(model.parameters()).device
    outs = [None] * len(line_tensors)
    batches = line_batches(line_tensors, bs)
    for sel in tqdm(batches, desc="CRNN forward (lines)", unit="batch",
                    mininterval=2, leave=False, disable=len(line_tensors) < 256):
        batch = collate_lines([line_tensors[i] for i in sel]).to(device)
        lg = model(batch).float().cpu()  # (b, T, C)
        for j, i in enumerate(sel):
            frac = line_tensors[i].shape[-1] / batch.shape[-1]
            T_i = max(1, int(round(lg.shape[1] * frac)))
            outs[i] = lg[j, :T_i]
    return outs


@torch.no_grad()
def crnn_logits_words(model, word_tensors, bs=64, device=None):
    device = device or next(model.parameters()).device
    outs = []
    for i in tqdm(range(0, len(word_tensors), bs), desc="CRNN forward (words)",
                  unit="batch", mininterval=2, leave=False,
                  disable=len(word_tensors) < 256):
        batch = torch.stack(word_tensors[i: i + bs]).to(device)
        outs.append(model(batch).float().cpu())
    return torch.cat(outs)


def unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def data_parallel(model, device_ids=None):
    import torch
    n = torch.cuda.device_count()
    ids = device_ids if device_ids is not None else list(range(n))
    ids = [i for i in ids if i < n]
    if len(ids) <= 1:
        return model
    return torch.nn.DataParallel(model, device_ids=ids)


@torch.no_grad()
def ar_decode(model, imgs: torch.Tensor, bs=32, device=None):
    device = device or next(model.parameters()).device
    tok = unwrap(model).tokenizer
    hyps = []
    for i in tqdm(range(0, len(imgs), bs), desc="AR decode", unit="batch",
                  mininterval=2, leave=False, disable=len(imgs) < 256):
        batch = imgs[i: i + bs].to(device)
        p = model(batch).softmax(-1)
        labels, _ = tok.decode(p)
        hyps.extend(labels)
    return hyps


def greedy_decode_ctc(logits_list, charset):
    from .ctc import greedy_ctc_decode
    hyps = []
    for lg in logits_list:
        pr = torch.softmax(lg, dim=-1)
        hyps.append(greedy_ctc_decode(pr, charset, blank=0))
    return hyps
